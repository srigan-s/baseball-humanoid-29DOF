"""Unsupported M17 manipulation with a single rigid left-hand attachment."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .baseball import Physics, add_bat_geometry
from .standing import StandingExperiment
from .variants import variant_xml
from ..control.grip import GRASPS, SPEED, GripMotion, compose, error
from ..control.motion import Pose, hand_pose
from ..estimation.so3 import quaternion


def grip_model(physics):
    root = ET.fromstring(variant_xml('floating-torque'))
    root.find('option').set('gravity', f'0 0 {-physics.gravity_m_s2}')
    wrist = root.find(".//body[@name='left_wrist_yaw_link']")
    site = wrist.find("site[@name='left_hand']")
    rotation = GRASPS['left'].rotation.T
    origin = np.fromstring(site.get('pos'), sep=' ')-rotation@GRASPS['left'].position
    bat = ET.SubElement(wrist, 'body', name='bat', pos=' '.join(map(str, origin)),
                        quat=' '.join(map(str, quaternion(rotation))))
    add_bat_geometry(bat, physics.bat_mass_kg)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


class GripExperiment(StandingExperiment):
    def __init__(self, config=None):
        physics = Physics.load(config) if config else Physics.load()
        super().__init__(model=grip_model(physics))

    def reset(self):
        super().reset()
        motion = GripMotion(self.model, self.data, self.cfg['control_dt_s'])
        self.data.qpos[motion.q] = motion.plan.qpos[motion.q]
        mujoco.mj_forward(self.model, self.data)
        self.controller.reference[:] = self.data.qpos
        self.controller.com_reference[:] = self.data.body('pelvis').subtree_com
        self.controller.motion = motion
        self.controller.motion_kp = 1600.

    def errors(self):
        body = self.data.body('bat')
        bat = Pose(body.xpos, body.xmat.reshape(3, 3))
        target, _ = self.controller.motion.command(self.data.time)
        tracking = error(target, bat)
        closure = error(compose(bat, GRASPS['right']), hand_pose(self.data, 'right'))
        return [np.linalg.norm(v) for v in (tracking[:3], tracking[3:], closure[:3], closure[3:])]

    def step(self):
        super().step()
        motion = self.controller.motion
        q = self.data.qpos[motion.q]
        if (np.any(q < motion.lower) or np.any(q > motion.upper)
                or np.max(abs(self.data.qvel[motion.v])) > SPEED):
            self.data.ctrl[:] = 0.
            self.failure = 'Arm position or velocity limit exceeded'
            raise RuntimeError(self.failure)
