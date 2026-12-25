"""Side-on batting practice: a timed cross-plate swing at a repeatable lob."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..control.grip import GRASPS, READY
from ..control.motion import Pose
from ..estimation.so3 import exp, quaternion
from .batting import Batting, Swing


PLATE_X = .74
RELEASE = .825
FLIGHT = .45
SPEED = 3.5
LAUNCH_Y = .07+SPEED*FLIGHT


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
    marker('cylinder', (PLATE_X, y, .04), '.21 .04', steel)
    marker('cylinder', (PLATE_X, y, .43), '.035 .4', steel)
    marker('box', (PLATE_X, y, .85), '.145 .13 .14', '.75 .16 .06 1')
    marker('cylinder', (PLATE_X, y-.135, .85), '.084 .012', steel, quat='1 1 0 0')


class CrossPlateSwing(Swing):
    ready = Pose([.13, 0., .76], exp([0., np.deg2rad(65), 0.])@READY.rotation)
    # Seed the redundant left elbow away from the torso.
    arm_seed = (-.4, .25, -.9, .1, 0, 0, 0, -.4, -.25, .5, .1, 0, 0, 0)

    def __init__(self, model, data, period):
        super().__init__(model, data, period)
        self.start = .15
        self.windup = .65
        self.duration = .95
        self.back = np.array([0., .033, 0., 0., 0., -.20])
        self.end = -self.back


class AtBat(Batting):
    motion_type = CrossPlateSwing
    forward_axis = 1

    def fair_landing(self):
        x, y = self.landing
        return y > 0 and abs(x-PLATE_X) <= y

    def scene(self, c):
        root = super().scene(c)
        root.remove(root.find('contact'))
        world = root.find('worldbody')
        world.remove(world.find("geom[@name='tee_top']"))
        bat = world.find("body[@name='bat']")
        pose = self.motion_type.ready
        bat.set('pos', ' '.join(map(str, pose.position)))
        bat.set('quat', ' '.join(map(str, quaternion(pose.rotation))))
        for joint in world.iter('joint'):
            if joint.get('name', '').endswith('_slide'):
                joint.set('stiffness', '4000')
        add_field(root)
        return root

    def reset(self):
        super().reset()
        self.controller.motion_kp = 900.
        # Match both gravity force and moment about the lower grip. The
        # outboard center of mass puts opposite vertical loads on the hands.
        bat = self.model.body('bat')
        lower, upper = (GRASPS[side].position[1] for side in ('left', 'right'))
        fraction = (bat.ipos[1]-lower)/(upper-lower)
        weight = bat.mass[0]*self.model.opt.gravity
        self.controller.hand_loads = {'left': (1-fraction)*weight, 'right': fraction*weight}
        self.ball.qpos[:3] = [PLATE_X, LAUNCH_Y, .85]
        self.ball_force = self.data.xfrc_applied[self.model.body('baseball').id, :3]
        self.ball_force[:] = -self.model.body('baseball').mass[0]*self.model.opt.gravity
        self.released = False
        mujoco.mj_forward(self.model, self.data)

    def step(self):
        if not self.released and self.data.time >= RELEASE-1e-9:
            self.ball_force[:] = 0.
            self.ball.qvel[:3] = [0., -SPEED, (1.055-.85)/FLIGHT-.5*self.model.opt.gravity[2]*FLIGHT]
            self.released = True
        super().step()
