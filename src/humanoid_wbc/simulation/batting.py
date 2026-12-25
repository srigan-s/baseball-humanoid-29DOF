"""Torque-driven, contact-only batting with a free bat and ball."""
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from .grip import GripExperiment, grip_xml
from ..control.grip import GripMotion, GRASPS
from ..control.motion import Pose, TrajectoryPoint, quintic
from ..control.balance import BalancePlanner
from ..control.interception import feasible, intercept, Plan
from ..estimation.sensors import add_estimator_imu
from ..estimation.ball import BallFilter
from .ball_sensor import BallSensor


PLATE = np.array([.45, 0., 1.55])


class Swing(GripMotion):
    def __init__(self, model, data, period):
        super().__init__(model, data, period)
        self.start = .35
        self.windup = .7
        self.duration = .65
        self.recovery = 1.
        self.whole_body = False
        self.yaw_scale = .35
        self.blend = quintic(np.zeros(1), np.ones(1), np.zeros(1), np.zeros(1), 1.)
        self.back = np.array([0., 0., 0., 0., -.06, 0.])
        self.end = np.array([0., 0., 0., 0., .14, 0.])

    def elapsed(self, time):
        return time-self.start

    def reference(self, time):
        elapsed = self.elapsed(time)
        zero = np.zeros(6)
        for length, a, b in ((self.windup, zero, self.back),
                             (self.duration, self.back, self.end),
                             (self.recovery, self.end, zero)):
            if 0 <= elapsed < length:
                u = elapsed/length
                return (a+(b-a)*self.blend(u), (b-a)*self.blend(u, nu=1)/length,
                        (b-a)*self.blend(u, nu=2)/length**2)
            elapsed -= length
        return zero, zero, zero

    def update(self, data, reference):
        points = super().update(data, reference)
        if self.whole_body:
            left = points['left']
            rotation = left.pose.rotation@GRASPS['left'].rotation.T
            offset = rotation@([0., .675, 0.]-GRASPS['left'].position)
            omega, alpha = left.velocity[3:], left.acceleration[3:]
            tangent = np.cross(omega, offset)
            points['bat'] = TrajectoryPoint(data.time, Pose(left.pose.position+offset, rotation),
                left.velocity+np.r_[tangent, np.zeros(3)],
                left.acceleration+np.r_[np.cross(alpha, offset)+np.cross(omega, tangent), np.zeros(3)])
            tilt = self.reference(data.time)[0][4]
            for name, scale in [('waist_yaw', self.yaw_scale), ('left_hip_yaw', -.12), ('right_hip_yaw', -.12),
                                ('left_knee', .12), ('right_knee', .12),
                                ('left_ankle_pitch', -.06), ('right_ankle_pitch', -.06)]:
                index = self.model.joint(name+'_joint').qposadr[0]
                reference[index] = scale*(abs(tilt) if 'yaw' not in name else tilt)
        return points


class Batting(GripExperiment):
    motion_type = Swing
    forward_axis = 0

    def fair_landing(self):
        return .46 <= self.landing[0] <= 2. and abs(self.landing[1]) <= .25

    def scene(self, c):
        root = grip_xml(c)
        add_estimator_imu(root)
        world = root.find('worldbody')
        ball = ET.SubElement(world, 'body', name='baseball', pos=' '.join(map(str, PLATE)))
        ET.SubElement(ball, 'freejoint', name='ball_free')
        ET.SubElement(ball, 'geom', name='ball', type='sphere', size=str(c.ball_radius_m),
                      mass=str(c.ball_mass_kg), contype='4', conaffinity='11', priority='2',
                      solref='.004 .65', friction=f'{c.friction} .001 .0001', rgba='1 .98 .92 1')
        # The narrow support collides with the ball only (breakaway tee approximation).
        x, y, z = PLATE
        ET.SubElement(world, 'geom', name='tee_top', type='cylinder', size='.015',
                      fromto=f'{x} {y} 0 {x} {y} {z-c.ball_radius_m}', contype='8',
                      conaffinity='0', rgba='.25 .28 .31 1')
        ET.SubElement(ET.SubElement(root, 'contact'), 'pair', geom1='ball', geom2='tee_top',
                      condim='1', solref='.004 1')
        return root

    def reset(self):
        super().reset()
        self.swing = self.controller.motion
        self.ball = self.data.joint('ball_free')
        self.hit = self.exit = None
        self.landing = None
        self.first_collision = None
        self.phase = 'READY'
        self.phases = [self.phase]

    def physics_step(self):
        super().physics_step()
        s, d, m = self.swing, self.data, self.model
        elapsed = s.elapsed(d.time)
        phase = ('READY' if elapsed < 0 or elapsed >= s.windup+s.duration+s.recovery else
                 'WINDUP' if elapsed < s.windup else
                 'RECOVER' if elapsed >= s.windup+s.duration else
                 'FOLLOW_THROUGH' if self.hit else 'SWING')
        ball, barrel = m.geom('ball').id, m.geom('barrel').id
        contact = None
        for c in d.contact:
            if ball not in c.geom:
                continue
            other = int(sum(c.geom)-ball)
            if self.first_collision is None:
                self.first_collision = dict(time_s=d.time, geom=m.geom(other).name)
            if other == barrel:
                contact = c
        if contact is not None:
            phase = 'CONTACT'
            if self.hit is None:
                j = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, j, None, contact.pos, m.body('bat').id)
                self.hit = dict(time_s=d.time, position_m=contact.pos.tolist(),
                                velocity_m_s=(j@d.qvel).tolist())
        elif self.hit and self.exit is None:
            self.exit = self.ball.qvel[:3].copy()
        if self.exit is not None and self.landing is None and any(
                set(c.geom) == {m.geom('ball').id, m.geom('floor').id} for c in d.contact):
            self.landing = self.ball.qpos[:2].copy()
        if phase != self.phase:
            self.phase = phase
            self.phases.append(phase)


@dataclass(frozen=True)
class Pitch:
    speed: float = 1.3
    height: float = 1.55
    lateral: float = 0.
    degraded: bool = False
    mass_scale: float = 1.
    friction_scale: float = 1.


class Pitched(Batting):
    def __init__(self, pitch, seed, mode='predictive'):
        self.pitch, self.seed, self.mode = pitch, seed, mode
        super().__init__()

    def scene(self, c):
        root = super().scene(replace(c, bat_mass_kg=c.bat_mass_kg*self.pitch.mass_scale))
        root.remove(root.find('contact'))
        world = root.find('worldbody')
        world.remove(world.find("geom[@name='tee_top']"))
        for geom in world.findall('.//geom'):
            if '_pad_' in geom.get('name', ''):
                geom.set('friction', f'{self.pitch.friction_scale} .005 .0001')
        return root

    def reset(self):
        super().reset()
        p = self.pitch
        flight = 1.2/p.speed
        self.ball.qpos[:3] = PLATE+[1.2, 0., 0.]
        self.ball.qvel[:3] = [-p.speed, p.lateral/flight,
                              (p.height-PLATE[2])/flight-.5*self.model.opt.gravity[2]*flight]
        mujoco.mj_forward(self.model, self.data)
        self.sensor = BallSensor(self.seed, degraded=p.degraded)
        self.filter = BallFilter(acceleration_psd=.0001)
        self.swing.windup = .29
        self.swing.start = np.inf
        self.plan = self.proposal = None
        self.estimation = []
        self.residual = np.zeros(5)
        self.residual_rejected = False
        if self.mode in ('mpc', 'learned'):
            self.controller.balance = BalancePlanner('mpc', self.controller.com_reference)
            self.swing.whole_body = True
        if self.mode == 'fixed':
            self.commit(Plan(.92-self.swing.windup-.55*self.swing.duration, .92, 0., .06, 0.))

    def commit(self, plan):
        if self.mode == 'learned':
            dt, dy, angle, duration, yaw = self.residual
            candidate = replace(plan, start=plan.start+dt-.55*duration,
                                lateral=float(np.clip(plan.lateral+dy, -.012, .012)),
                                angle=float(np.clip(plan.angle+angle, .05, .07)))
            self.swing.duration += duration
            if candidate.start >= self.data.time and feasible(
                    self.swing, candidate, self.data.body('pelvis').subtree_com):
                plan = candidate
                self.swing.yaw_scale += yaw
            else:
                self.swing.duration -= duration
                self.residual_rejected = True
        self.plan = plan
        self.swing.start = plan.start
        self.swing.back[1] = self.swing.end[1] = plan.lateral
        self.swing.back[4] += plan.angle-.06
        self.swing.end[4] += plan.angle-.06

    def step(self):
        if not self.hit and self.step_count % 10 == 0:
            t = self.data.time
            obs = self.sensor.sample(t, self.ball.qpos[:3])
            self.filter.observe(t, obs.value, obs.sigma)
            # Truth is for free-flight scoring only. Never score a bounce as ballistic.
            if self.filter.accepted >= 2 and self.first_collision is None:
                self.estimation.append(self.filter.state[:3]-self.ball.qpos[:3])
            if self.plan is None and .14 <= t <= .55:
                self.proposal = intercept(self.filter, t, PLATE[0], self.swing,
                                          self.data.body('pelvis').subtree_com)
                # Reserve the 40 ms preparation window plus two camera periods
                # so a late noisy frame cannot erase an already feasible stroke.
                if self.proposal and self.proposal.start-t <= .04+2*self.sensor.period_ms/1000:
                    self.commit(self.proposal)
        super().step()


class AimPitch(Pitched):
    """Compact MPC stroke. Choose a lateral target at the last pre-commit observation."""

    targets = (-.008, 0., .008)
    observation_scale = (.02, .04, .015)

    def __init__(self, pitch, seed, selector=None):
        self.selector = selector
        super().__init__(pitch, seed, 'mpc')

    def reset(self):
        super().reset()
        self.swing.windup, self.swing.duration = .26, .50
        # Keep MPC balance and the torque QP, without the extra waist/leg and barrel targets.
        self.swing.whole_body = False
        self.aim_observation = self.aim_action = None

    def commit(self, plan):
        forecast, _ = self.filter.predict(plan.contact)
        self.aim_observation = np.divide([forecast[1], forecast[4], plan.sigma],
                                         self.observation_scale).astype(np.float32)
        if self.selector is not None:
            action = self.selector(self.aim_observation.copy())
            if (isinstance(action, bool) or not isinstance(action, (int, np.integer))
                    or not 0 <= action < len(self.targets)):
                raise ValueError('Expected a discrete aim index')
            self.aim_action = int(action)
            candidate = replace(plan, lateral=self.targets[action])
            if feasible(self.swing, candidate, self.data.body('pelvis').subtree_com):
                plan = candidate
            else:
                self.residual_rejected = True
        super().commit(plan)
