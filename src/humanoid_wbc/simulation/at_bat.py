"""Side-on batting practice with a waist-driven swing and measured pitch timing."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..control.balance import BalancePlanner
from ..control.grip import GRASPS, READY
from ..control.motion import Pose
from ..estimation.ball import BallFilter
from ..estimation.so3 import exp, quaternion
from .ball_sensor import BallSensor
from .batting import Batting, Swing
from .model import control_stride


PLATE_X = .74
CONTACT_Y = .07
START = .25
WINDUP = 1.45
DURATION = 2.25
RECOVERY = 1.45
REPLAY_TIME = START+WINDUP+DURATION+RECOVERY+.85
CONTACT = START+WINDUP+DURATION/2
PITCH_DISTANCE = 60*.3048
LAUNCH_Y = CONTACT_Y+PITCH_DISTANCE
LAUNCH_HEIGHT = 1.8
PLATE_HEIGHT = .99
FLIGHT = .45
RELEASE = CONTACT-FLIGHT
SPEED = PITCH_DISTANCE/FLIGHT
PRACTICE_MASS = .020
IMPACT_DT = .00001
UPDATE_FRAME = 20  # Frame zero is taken at release.
UPDATE = RELEASE+UPDATE_FRAME*BallSensor.period_ms/1000
MAX_DELAY = .004


def add_field(root):
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('rgba', '.075 .31 .17 1')
    # Append after the robot so the plant and controller foot site IDs agree.
    field = ET.SubElement(world, 'body', name='field')
    white = '.98 .96 .84 1'
    steel = '.12 .18 .25 1'

    def marker(kind, xyz, size, color, **kwargs):
        ET.SubElement(field, 'site', type=kind, pos=' '.join(map(str, xyz)),
                      size=size, rgba=color, **kwargs)

    marker('cylinder', (PLATE_X, 0, 0), '1.23 .002', '.54 .26 .13 1')
    for sign in (-1, 1):
        x = PLATE_X+sign*.74
        for edge in (-1, 1):
            marker('box', (x+edge*.37, 0, .003), '.012 .84 .001', white)
            marker('box', (x, edge*.84, .003), '.37 .012 .001', white)
        ET.SubElement(field, 'site', type='capsule', size='.012', rgba=white,
                      fromto=f'{PLATE_X+sign*.21} 0 .004 {PLATE_X+sign*4.21} 4 .004')
    marker('box', (PLATE_X, .105, .004), '.21 .105 .002', white)
    marker('box', (PLATE_X, 0, .004), '.148 .148 .002', white, euler='0 0 .785398')
    # The machine and chalk are visual sites, never extra contact surfaces.
    y = LAUNCH_Y+.18
    marker('cylinder', (PLATE_X, y, .002), '2.74 .002', '.54 .26 .13 1')
    marker('cylinder', (PLATE_X, y, .04), '.21 .04', steel)
    marker('cylinder', (PLATE_X, y, LAUNCH_HEIGHT/2), f'.035 {LAUNCH_HEIGHT/2}', steel)
    marker('box', (PLATE_X, y, LAUNCH_HEIGHT), '.145 .13 .14', '.75 .16 .06 1')
    marker('cylinder', (PLATE_X, y-.135, LAUNCH_HEIGHT), '.084 .012', steel, quat='1 1 0 0')


class CrossPlateSwing(Swing):
    ready = Pose([.31, 0., .90], exp([0., np.deg2rad(65)-.8, 0.])@READY.rotation)
    # Keep the redundant elbows on the same IK branch through plate crossing.
    arm_seed = (-.625, .169, -.339, .074, -.944, .92, -.015,
                -1.264, -.122, .062, .714, .737, 1.063, .266)

    def __init__(self, model, data, period):
        super().__init__(model, data, period)
        self.start = START
        self.windup = WINDUP
        self.duration = DURATION
        self.recovery = RECOVERY
        self.arc = 1.65
        self.drop = np.array([-.18, 0., -.18, 0., .8, 0.])
        self.waist = model.joint('waist_yaw_joint')
        self.delay = 0.

    def segment(self, time, length):
        u = np.clip(time/length, 0., 1.)
        return np.array([self.blend(u, nu=i)[0]/length**i for i in range(3)])

    def clock(self, time):
        # Blend one measured arrival correction into the running stroke, with
        # continuous position, velocity and acceleration at both boundaries.
        return np.array([time-self.start, 1., 0.])-self.delay*self.segment(time-UPDATE, .22)

    def elapsed(self, time):
        return self.clock(time)[0]

    def turn(self, t):
        load = self.segment(t, self.windup)
        t -= self.windup
        drive = self.segment(t, self.duration)
        reset = self.segment(t-self.duration, self.recovery)
        return self.arc*(-load+2*drive-reset)

    def path(self, time):
        t, speed, acc = self.clock(time)
        yaw = self.turn(t)
        t -= self.windup
        half = self.duration/2
        dip = self.segment(t, half)-self.segment(t-half, half)
        for curve in (yaw, dip):
            curve[2] = curve[2]*speed**2+curve[1]*acc
            curve[1] *= speed
        return yaw, dip

    def targets(self, time):
        yaw, dip = self.path(time)
        angle, rate, acceleration = yaw
        value, velocity, acc = dip[:, None]*self.drop
        local = Pose(self.ready.position+value[:3], exp(value[3:])@self.ready.rotation)
        # Compose the torso-frame arm path with the waist yaw. The waist
        # axis runs through world X=Y=0 in the nominal stance.
        rotation = exp([0., 0., angle])
        omega = np.array([0., 0., rate])
        alpha = np.array([0., 0., acceleration])
        bat = Pose(rotation@local.position, rotation@local.rotation)
        vel = rotation@velocity[:3]
        spin = rotation@velocity[3:]
        tangent = np.cross(omega, bat.position)
        twist = np.r_[vel+tangent, spin+omega]
        derivative = np.r_[rotation@acc[:3]+np.cross(alpha, bat.position)+np.cross(omega, tangent+2*vel),
                           rotation@acc[3:]+alpha+np.cross(omega, spin)]
        return local, yaw, bat, self.hand_targets(time, bat, twist, derivative)

    def command(self, time):
        _, _, bat, hands = self.targets(time)
        return bat, hands

    def update(self, data, reference):
        local, yaw, _, hands = self.targets(data.time)
        self.advance(local)
        reference[self.q] = self.plan.qpos[self.q]
        # Lead with the hips. Only the upper body compensates for the late
        # camera update, so the planted base never needs to chase it.
        self.hip = .15*self.turn(data.time-self.start+.14)
        self.torso = yaw-self.hip
        reference[3:7] = quaternion(exp([0., 0., self.hip[0]]))
        reference[self.waist.qposadr] = self.torso[0]
        return hands

    def posture(self, data, error, desired, weights):
        _, rate, acceleration = self.hip
        desired[5] = acceleration+225*error[5]+30*(rate-data.qvel[5])
        weights[5] = 25.
        _, rate, acceleration = self.torso
        i = self.waist.dofadr[0]
        desired[i] = acceleration+400*error[i]+40*(rate-data.qvel[i])
        weights[i] = 40.


class AtBat(Batting):
    motion_type = CrossPlateSwing
    forward_axis = 1
    replay_time = REPLAY_TIME

    def __init__(self, seed=0, *, regulation_ball=False):
        self.seed = seed
        self.regulation_ball = regulation_ball
        super().__init__()

    def reset_stance(self):
        super().reset_stance()
        # Mirrored leg IK: soles 0.457 m apart, flat, toes turned out 0.16 rad.
        data = self.robot.data
        data.qpos[2] = .75
        for side, sign in (('left', 1), ('right', -1)):
            for name, angle in [('hip_pitch', -.2959583), ('hip_roll', sign*.2402763),
                                ('hip_yaw', sign*.0546903), ('knee', .610201),
                                ('ankle_pitch', -.2925171), ('ankle_roll', -sign*.1880665)]:
                data.joint(f'{side}_{name}_joint').qpos[0] = angle
        mujoco.mj_forward(self.robot.model, data)

    def fair_landing(self):
        x, y = self.landing
        return y > 0 and abs(x-PLATE_X) <= y

    def scene(self, c):
        root = super().scene(c)
        root.remove(root.find('contact'))
        world = root.find('worldbody')
        world.remove(world.find("geom[@name='tee_top']"))
        # Keep the practice ball visible against home plate from above.
        ball = world.find(".//geom[@name='ball']")
        ball.set('rgba', '1 .18 .04 1')
        if not self.regulation_ball:
            ball.set('mass', str(PRACTICE_MASS))
        bat = world.find("body[@name='bat']")
        bat.find("geom[@name='barrel']").attrib.update(priority='3', solref='.00015 .45')
        pose = self.motion_type.ready
        bat.set('pos', ' '.join(map(str, pose.position)))
        bat.set('quat', ' '.join(map(str, quaternion(pose.rotation))))
        for joint in world.iter('joint'):
            if joint.get('name', '').endswith('_slide'):
                joint.set('stiffness', '9000')
        add_field(root)
        return root

    def reset(self):
        super().reset()
        self.controller.motion_kp = 1200.
        self.controller.posture_task = self.swing.posture
        self.controller.balance = BalancePlanner('mpc', self.controller.com_reference)
        # Match both gravity force and moment about the lower grip. The
        # outboard center of mass puts opposite vertical loads on the hands.
        bat = self.model.body('bat')
        lower, upper = (GRASPS[side].position[1] for side in ('left', 'right'))
        fraction = (bat.ipos[1]-lower)/(upper-lower)
        weight = bat.mass[0]*self.model.opt.gravity
        self.controller.hand_loads = {'left': (1-fraction)*weight, 'right': fraction*weight}
        self.ball.qpos[:3] = [PLATE_X, LAUNCH_Y, LAUNCH_HEIGHT]
        self.ball_force = self.data.xfrc_applied[self.model.body('baseball').id, :3]
        self.hold_force = -self.model.body('baseball').mass[0]*self.model.opt.gravity
        self.ball_force[:] = self.hold_force
        self.released = False
        self.impact_min_normal = np.inf
        self.peak_overlap = 0.
        self.sensor = BallSensor(self.seed)
        dt = self.model.opt.timestep
        self.release_step = control_stride(dt, RELEASE)
        self.sensor_stride = control_stride(dt, self.sensor.period_ms/1000)
        self.impact_window = range(control_stride(dt, CONTACT-.005), control_stride(dt, CONTACT+.010))
        self.impact_substeps = control_stride(IMPACT_DT, dt)
        self.filter = BallFilter(acceleration_psd=.0001)
        self.estimation = []
        mujoco.mj_forward(self.model, self.data)

    def physics_step(self):
        # At 40.64 m/s the ball travels farther than its radius in one
        # outer tick. Resolve contact and separation inside that tick.
        if self.step_count not in self.impact_window:
            return super().physics_step()
        dt = self.model.opt.timestep
        barrel = self.model.geom('barrel').id
        try:
            self.model.opt.timestep = IMPACT_DT
            for _ in range(self.impact_substeps):
                super().physics_step()
                self.check_support()
                for contact in self.data.contact:
                    if barrel in contact.geom:
                        self.peak_overlap = max(self.peak_overlap, -contact.dist)
                self.impact_min_normal = min(self.impact_min_normal, self.forces()[:, 0].min())
                if self.impact_min_normal <= 0:
                    raise RuntimeError('Grasp lost during impact')
        finally:
            self.model.opt.timestep = dt

    def step(self):
        if self.failure:
            raise RuntimeError(self.failure)
        if self.step_count < self.release_step:
            # Passive viewer sync clears xfrc_applied when updating mouse perturbations.
            self.ball_force[:] = self.hold_force
        elif self.step_count == self.release_step:
            self.ball_force[:] = 0.
            vz = (PLATE_HEIGHT-LAUNCH_HEIGHT)/FLIGHT-.5*self.model.opt.gravity[2]*FLIGHT
            self.ball.qvel[:3] = [0., -SPEED, vz]
            self.released = True
        since_release = self.step_count-self.release_step
        if self.released and self.first_collision is None and since_release % self.sensor_stride == 0:
            # The common tracker expects an incoming pitch along negative X.
            x, y, z = self.ball.qpos[:3]
            position = np.array([y, -x, z])
            obs = self.sensor.sample(self.data.time, position)
            self.filter.observe(obs.time, obs.value, obs.sigma)
            if self.filter.accepted >= 2:
                self.estimation.append(self.filter.state[:3]-position)
            if since_release == UPDATE_FRAME*self.sensor_stride:
                crossing = self.filter.intercept(CONTACT_Y)
                if crossing is not None and crossing.covariance[0, 0] < .025**2:
                    # A larger phase change can unload the lower hand on impact.
                    self.swing.delay = float(np.clip(crossing.time-CONTACT, -MAX_DELAY, MAX_DELAY))
        super().step()
