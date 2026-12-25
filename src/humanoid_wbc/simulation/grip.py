"""M17 free bat held by two pairs of compliant, opposed finger banks."""
import xml.etree.ElementTree as ET
from time import perf_counter_ns

import mujoco
import numpy as np

from .baseball import Physics, add_bat_geometry
from .model import control_stride
from .standing import StandingExperiment
from .variants import variant_xml
from ..control.grip import GRASPS, READY, SPEED, GripMotion, compose, error
from ..control.whole_body_qp import WholeBodyQP
from ..control.motion import Pose, hand_pose
from ..estimation.so3 import quaternion


def add_fingers(wrist, side):
    wrist.remove(wrist.find(f"geom[@mesh='{side}_rubber_hand']"))
    ET.SubElement(wrist, 'geom', type='box', pos='.031 0 0', size='.012 .034 .041',
                  contype='0', conaffinity='0', material='metal')
    ET.SubElement(wrist, 'geom', type='box', pos='.036 0 0', size='.006 .061 .009',
                  contype='0', conaffinity='0', rgba='.24 .27 .3 1')
    for sign, name in ((-1, 'inner'), (1, 'outer')):
        bank = ET.SubElement(wrist, 'body', name=f'{side}_{name}', pos='.08 0 0')
        ET.SubElement(bank, 'joint', name=f'{side}_{name}_slide', type='slide',
                      axis=f'0 {sign} 0', range='-.012 .032', stiffness='1800',
                      springref='-.009', damping='18', frictionloss='0', armature='.01')
        ET.SubElement(bank, 'geom', type='capsule', size='.006', mass='.004',
                      fromto=f'-.041 {sign*.027} -.03 -.041 {sign*.027} .03',
                      contype='0', conaffinity='0', material='metal')
        for i, z in enumerate((-.030, -.010, .010, .030)):
            # Four bent digits per bank, with two contact pads straddling the shaft.
            points = [(-.041, .027), (-.009, .018), (0., .021), (.009, .018), (.021, .011)]
            for (x, y), (u, v) in zip(points, points[1:]):
                ET.SubElement(bank, 'geom', type='capsule', size='.006',
                              fromto=f'{x} {sign*y} {z} {u} {sign*v} {z}',
                              mass='.002', contype='0', conaffinity='0', material='metal')
            for j, x in enumerate((-.009, .009)):
                ET.SubElement(bank, 'geom', name=f'{side}_{name}_pad_{i}_{j}', type='sphere',
                              pos=f'{x} {sign*.01786} {z}', size='.007', mass='.001',
                              contype='0', conaffinity='2', priority='2', friction='1 .005 .0001',
                              solref='.002 1', solimp='.95 .99 .001', rgba='.15 .18 .22 1')


def grip_xml(physics):
    root = ET.fromstring(variant_xml('floating-torque'))
    root.remove(root.find('keyframe'))
    root.find('option').attrib.update(gravity=f'0 0 {-physics.gravity_m_s2}', timestep='.001',
                                      cone='elliptic', impratio='50')
    for side in GRASPS:
        add_fingers(root.find(f".//body[@name='{side}_wrist_yaw_link']"), side)
    bat = ET.SubElement(root.find('worldbody'), 'body', name='bat',
                        pos=' '.join(map(str, READY.position)),
                        quat=' '.join(map(str, quaternion(READY.rotation))))
    ET.SubElement(bat, 'freejoint', name='bat_free')
    add_bat_geometry(bat, physics.bat_mass_kg)
    root.find("worldbody/geom[@name='floor']").set('conaffinity', '3')
    return root


class GripExperiment(StandingExperiment):
    motion_type = GripMotion
    scene = staticmethod(grip_xml)

    def __init__(self, config=None):
        physics = Physics.load(config) if config else Physics.load()
        root = ET.fromstring(variant_xml('floating-torque'))
        wrist = root.find(".//body[@name='left_wrist_yaw_link']")
        rotation = GRASPS['left'].rotation.T
        center = [.08, 0., 0.]+rotation@([0., .675, 0.]-GRASPS['left'].position)
        ET.SubElement(wrist, 'site', name='bat_target', pos=' '.join(map(str, center)),
                      quat=' '.join(map(str, quaternion(rotation))), size='.001')
        self.robot = StandingExperiment(model=mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')))
        self.cfg = self.robot.cfg
        self.model = m = mujoco.MjModel.from_xml_string(ET.tostring(self.scene(physics), encoding='unicode'))
        self.data = mujoco.MjData(m)
        self.robot.model.opt.gravity[:] = m.opt.gravity
        self.stride = control_stride(m.opt.timestep, self.cfg['control_dt_s'])
        self.target = None
        # Finger joints interrupt the G1 joint ordering. Map by name, not prefix.
        joints = [m.joint(self.robot.model.joint(i).name).id for i in range(1, self.robot.model.njnt)]
        self.q = np.r_[:7, m.jnt_qposadr[joints]]
        self.v = np.r_[:6, m.jnt_dofadr[joints]]
        self.slides = [m.joint(f'{side}_{bank}_slide').qposadr[0]
                       for side in GRASPS for bank in ('inner', 'outer')]
        self.reset()

    def reset_stance(self):
        self.robot.reset()

    def reset(self):
        self.reset_stance()
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        r = self.robot
        motion = self.motion_type(r.model, r.data, self.cfg['control_dt_s'])
        r.data.qpos[motion.q] = motion.plan.qpos[motion.q]
        mujoco.mj_forward(r.model, r.data)
        self.controller = WholeBodyQP(r.model, r.data)
        self.controller.motion = motion
        self.controller.motion_kp = 4900.
        d.qpos[self.q] = r.data.qpos
        self.set_open(False)
        mujoco.mj_forward(m, d)
        self.foot_initial = d.site_xpos[self.controller.sites].copy()
        self.step_count = 0
        self.latency_us = []
        self.failure = None

    def set_open(self, opened):
        self.opened = opened
        self.model.qpos_spring[self.slides] = .030 if opened else -.009

    def forces(self):
        """Rows are left/right; columns are summed squeeze and signed upward load."""
        loads = np.zeros((2, 2))
        force = np.empty(6)
        handle = self.model.geom('handle').id
        for i, contact in enumerate(self.data.contact):
            if handle not in contact.geom:
                continue
            other = self.model.geom(int(sum(contact.geom)-handle)).name
            if '_pad_' in other:
                mujoco.mj_contactForce(self.model, self.data, i, force)
                # Contact force acts on geom 2 in a normal-first contact frame.
                sign = 1 if contact.geom[1] == handle else -1
                vertical = sign*(contact.frame.reshape(3, 3)[:, 2]@force[:3])
                loads[int(other.startswith('right'))] += [force[0], vertical]
        return loads

    def errors(self):
        body = self.data.body('bat')
        bat = Pose(body.xpos, body.xmat.reshape(3, 3))
        target, _ = self.controller.motion.command(self.data.time)
        tracking = error(target, bat)
        closure = [error(compose(bat, grip), hand_pose(self.data, side))
                   for side, grip in GRASPS.items()]
        return [np.linalg.norm(tracking[:3]), np.linalg.norm(tracking[3:]),
                max(np.linalg.norm(e[:3]) for e in closure), max(np.linalg.norm(e[3:]) for e in closure)]

    def physics_step(self):
        m, d = self.model, self.data
        mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        if any(w.number for w in d.warning) or not all(np.isfinite(a).all() for a in
                                                       (d.qpos, d.qvel, d.qacc)):
            raise RuntimeError('Invalid grip simulation state or clock')
        motion = self.controller.motion
        q = d.qpos[self.q[motion.q]]
        if (np.any(q < motion.lower) or np.any(q > motion.upper)
                or np.max(abs(d.qvel[self.v[motion.v]])) > SPEED):
            raise RuntimeError('Arm position or velocity limit exceeded')

    def step(self):
        m, d = self.model, self.data
        try:
            self.check_support()
            if self.step_count % self.stride == 0:
                start = perf_counter_ns()
                r = self.robot
                r.data.qpos[:] = d.qpos[self.q]
                r.data.qvel[:] = d.qvel[self.v]
                r.data.time = d.time
                mujoco.mj_forward(r.model, r.data)
                d.ctrl[:] = self.controller.solve(r.data)
                self.latency_us.append((perf_counter_ns()-start)/1000)
            self.physics_step()
            self.step_count += 1
            if abs(d.time-self.step_count*m.opt.timestep) > 1e-7:
                raise RuntimeError('Invalid grip simulation state or clock')
        except RuntimeError as exc:
            d.ctrl[:] = 0.
            self.failure = str(exc)
            raise
