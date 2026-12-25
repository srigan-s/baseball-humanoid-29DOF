"""Torque-driven, contact-only batting with a free bat and ball."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .grip import GripExperiment, grip_xml
from ..control.grip import GripMotion
from ..control.motion import quintic


PLATE = np.array([.45, 0., 1.55])


class Swing(GripMotion):
    def __init__(self, model, data, period):
        super().__init__(model, data, period)
        self.start = .35
        self.windup = .7
        self.duration = .65
        self.recovery = 1.
        self.blend = quintic(np.zeros(1), np.ones(1), np.zeros(1), np.zeros(1), 1.)
        self.back = np.array([0., 0., 0., 0., -.06, 0.])
        self.end = np.array([0., 0., 0., 0., .14, 0.])

    def reference(self, time):
        elapsed = time-self.start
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


class Batting(GripExperiment):
    motion_type = Swing

    def scene(self, c):
        root = grip_xml(c)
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
        self.phase = 'READY'
        self.phases = [self.phase]

    def step(self):
        super().step()
        s, d, m = self.swing, self.data, self.model
        elapsed = d.time-s.start
        phase = ('READY' if elapsed < 0 or elapsed >= s.windup+s.duration+s.recovery else
                 'WINDUP' if elapsed < s.windup else
                 'RECOVER' if elapsed >= s.windup+s.duration else
                 'FOLLOW_THROUGH' if self.hit else 'SWING')
        contact = next((c for c in d.contact if set(c.geom) == {m.geom('ball').id, m.geom('barrel').id}), None)
        if contact is not None:
            phase = 'CONTACT'
            if self.hit is None:
                j = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, j, None, contact.pos, m.body('bat').id)
                self.hit = dict(time_s=d.time, position_m=contact.pos.tolist(),
                                velocity_m_s=(j@d.qvel).tolist())
        elif self.hit and self.exit is None:
            self.exit = self.ball.qvel[:3].copy()
        if phase != self.phase:
            self.phase = phase
            self.phases.append(phase)
