"""M15 G1 scene. A passive pivot fixture, not the robot, moves the bat."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

from .model import ROOT, control_stride
from .standing import StandingExperiment
from .variants import variant_xml


@dataclass(frozen=True)
class Physics:
    timestep_s: float
    solver_iterations: int
    gravity_m_s2: float
    drag_kg_m: float
    pitch_spin_rad_s: tuple[float, float, float]
    magnus_kg: float
    ball_mass_kg: float
    ball_radius_m: float
    bat_mass_kg: float
    bat_rate_rad_s: float
    contact_time_s: float
    damping_ratio: float
    friction: float
    launcher_distance_m: float
    speed_m_s: tuple[float, float]
    lateral_m: tuple[float, float]
    height_m: tuple[float, float]

    @classmethod
    def load(cls, path: Path = ROOT/'configs/baseball.yaml'):
        return cls(**yaml.safe_load(path.read_text()))

    def __post_init__(self):
        spin = np.asarray(self.pitch_spin_rad_s, float)
        if spin.shape != (3,) or not np.isfinite(spin).all():
            raise ValueError('Expected three finite spin components')
        object.__setattr__(self, 'pitch_spin_rad_s', tuple(spin.tolist()))
        for name in ('speed_m_s', 'lateral_m', 'height_m'):
            bounds = tuple(getattr(self, name))
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
                raise ValueError(f'Invalid bounds: {name}')
            object.__setattr__(self, name, bounds)
        if type(self.solver_iterations) is not int or self.solver_iterations < 1:
            raise ValueError('Expected positive solver iteration count')
        for name, value in vars(self).items():
            if name in ('drag_kg_m', 'magnus_kg'):
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f'Expected finite nonnegative {name}')
            elif not isinstance(value, tuple) and (not np.isfinite(value) or value <= 0):
                raise ValueError(f'Expected positive finite {name}')
        if self.speed_m_s[0] <= 0 or self.height_m[0] <= self.ball_radius_m or self.ball_radius_m >= HEIGHT:
            raise ValueError('Invalid speed, height or ball radius')
        if self.contact_time_s < 2*self.timestep_s:
            raise ValueError('Contact time must span at least two physics steps')
        control_stride(self.timestep_s, .001)


PLATE_X = .65
LANE_Y = -.65
HEIGHT = .90


def add_bat_geometry(bat, mass_kg):
    # Contiguous uniform-density wooden sections; MuJoCo sums their inertias.
    sections = [('knob', 0., .02, .024), ('handle', .02, .31, .013),
                ('taper1', .31, .43, .019), ('taper2', .43, .55, .026),
                ('barrel', .55, .84, .033)]
    volume = sum((b-a)*np.pi*r*r for _, a, b, r in sections)
    for name, a, b, radius in sections:
        color = '.24 .16 .13 1' if name == 'handle' else '.84 .54 .26 1'
        ET.SubElement(bat, 'geom', name=name, type='cylinder', size=str(radius),
                      fromto=f'0 {a} 0 0 {b} 0', density=str(mass_kg/volume),
                      contype='2', conaffinity='0', rgba=color)


def scene_xml(c: Physics):
    root = ET.fromstring(variant_xml('floating-torque'))
    root.find('option').attrib.update(timestep=str(c.timestep_s), iterations=str(c.solver_iterations),
                                      gravity=f'0 0 {-c.gravity_m_s2}')
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('rgba', '.10 .24 .19 1')
    # A site is visible but has no mass or collision surface.
    for side, y in [('left', .22), ('right', -.22)]:
        ET.SubElement(world, 'site', name=f'zone_{side}', type='box', pos=f'{PLATE_X} {LANE_Y+y} .9',
                      size='.003 .004 .25', rgba='1 .78 .22 .8')
    for z in (.65, 1.15):
        ET.SubElement(world, 'site', type='box', pos=f'{PLATE_X} {LANE_Y} {z}',
                      size='.003 .22 .004', rgba='1 .78 .22 .8')
    ET.SubElement(world, 'site', name='field_target', type='box', pos=f'5 {LANE_Y} .002',
                  size='1.5 1 .001', rgba='.2 .85 .55 .55')
    ET.SubElement(world, 'site', name='launcher', type='cylinder',
                  pos=f'{PLATE_X+c.launcher_distance_m} {LANE_Y} .9', size='.08 .12',
                  quat='1 0 1 0', rgba='.25 .6 .9 .8')
    for x, y, height in [(PLATE_X, LANE_Y-.68, .875),
                         (PLATE_X+c.launcher_distance_m, LANE_Y, .82)]:
        ET.SubElement(world, 'site', type='cylinder', fromto=f'{x} {y} 0 {x} {y} {height}',
                      size='.022', rgba='.35 .41 .47 1')
        ET.SubElement(world, 'site', type='cylinder', pos=f'{x} {y} .012',
                      size='.12 .012', rgba='.12 .15 .19 1')
    tee = ET.SubElement(world, 'body', name='tee', mocap='true', pos=f'{PLATE_X} {LANE_Y} 0')
    ET.SubElement(tee, 'geom', name='tee_top', type='cylinder', size='.022',
                  fromto=f'0 0 0 0 0 {HEIGHT-c.ball_radius_m}', contype='8', conaffinity='0',
                  rgba='.16 .16 .19 1')
    bat = ET.SubElement(world, 'body', name='bat', pos=f'{PLATE_X} {LANE_Y-.68} {HEIGHT}')
    ET.SubElement(bat, 'joint', name='pivot', type='hinge', axis='0 0 1',
                  range='-1.35 1.6', damping='.15')
    add_bat_geometry(bat, c.bat_mass_kg)
    ball = ET.SubElement(world, 'body', name='baseball', pos=f'{PLATE_X} {LANE_Y} {HEIGHT}')
    ET.SubElement(ball, 'freejoint', name='ball_free')
    ET.SubElement(ball, 'geom', name='ball', type='sphere', size=str(c.ball_radius_m),
                  mass=str(c.ball_mass_kg), contype='4', conaffinity='11', priority='2',
                  solref=f'{c.contact_time_s} {c.damping_ratio}', friction=f'{c.friction} .001 .0001',
                  rgba='1 .98 .92 1')
    # A frictionless support avoids a timestep-dependent tangential kick
    # when the barrel first touches the still-supported ball.
    ET.SubElement(ET.SubElement(root, 'contact'), 'pair', geom1='ball', geom2='tee_top',
                  condim='1', solref=f'{c.contact_time_s} 1')
    key = root.find("keyframe/key[@name='stand']")
    key.set('qpos', key.get('qpos')+f' 0 {PLATE_X} {LANE_Y} {HEIGHT} 1 0 0 0')
    return ET.tostring(root, encoding='unicode')


class BaseballScene:
    modes = ('tee', 'pitch', 'impact')

    def __init__(self, config: Physics):
        self.cfg = config
        self.model = mujoco.MjModel.from_xml_string(scene_xml(config))
        self.data = mujoco.MjData(self.model)
        self.robot = StandingExperiment()
        self.robot.model.opt.gravity[:] = self.model.opt.gravity
        self.stride = control_stride(config.timestep_s, self.robot.cfg['control_dt_s'])
        self.log_stride = control_stride(config.timestep_s, .001)
        self.ball_id = self.model.geom('ball').id
        self.bat_id = self.model.body('bat').id
        self.ball = self.data.joint('ball_free')
        self.pivot = self.data.joint('pivot')
        self.pivot_inertia = float(self.model.dof_M0[self.model.joint('pivot').dofadr[0]])
        r = self.robot.model
        if (self.pivot.qpos.size != 1 or self.model.joint('pivot').qposadr[0] != r.nq
                or self.model.joint('pivot').dofadr[0] != r.nv or self.model.nu != r.nu):
            raise ValueError('Expected unchanged robot followed by fixture and ball')
        self.reset('tee')

    def reset(self, mode, seed=42):
        if mode not in self.modes:
            raise ValueError('Unknown baseball mode')
        c, m, d = self.cfg, self.model, self.data
        self.robot.reset()
        mujoco.mj_resetDataKeyframe(m, d, m.key('stand').id)
        self.mode, self.seed, self.tick = mode, seed, 0
        self.events, self.trace, self.active = [], [], {}
        self.pitch_time = None
        self.pivot.qpos[0] = .40 if mode == 'impact' else .75
        if mode == 'impact':
            self.pivot.qvel[0] = -c.bat_rate_rad_s
        elif mode == 'pitch':
            d.mocap_pos[m.body('tee').mocapid[0], 2] = -2.
            rng = np.random.default_rng(seed)
            speed = rng.uniform(*c.speed_m_s)
            y, z = rng.uniform(*c.lateral_m), rng.uniform(*c.height_m)
            t = self.pitch_time = c.launcher_distance_m/speed
            self.ball.qpos[:3] = [PLATE_X+c.launcher_distance_m, LANE_Y, HEIGHT]
            self.ball.qvel[:3] = [-speed, y/t, (z-HEIGHT)/t+.5*c.gravity_m_s2*t]
            self.ball.qvel[3:] = c.pitch_spin_rad_s
        mujoco.mj_forward(m, d)
        self._sample()

    def _sample(self):
        self.trace.append([float(self.data.time), *self.ball.qpos[:3], *self.ball.qvel,
                           self.pivot.qpos[0], self.pivot.qvel[0]])

    def _control(self):
        # Only the original robot state enters inverse dynamics. The fixture
        # and free ball are separate world children, not additional G1 DOFs.
        r, d = self.robot, self.data
        r.data.qpos[:] = d.qpos[:r.model.nq]
        r.data.qvel[:] = d.qvel[:r.model.nv]
        r.data.time = d.time
        mujoco.mj_forward(r.model, r.data)
        r.check_support()
        if self.tick % self.stride == 0:
            d.ctrl[:] = r.controller.solve(r.data)

    def step(self):
        m, d = self.model, self.data
        try:
            if self.tick % self.log_stride == 0:
                self._control()
            before = self.ball.qvel[:3].copy()
            spin = self.ball.qvel[3:].copy()
            rate = float(self.pivot.qvel[0])
            if self.cfg.drag_kg_m or self.cfg.magnus_kg:
                self.ball.qfrc_applied[:3] = -self.cfg.drag_kg_m*np.linalg.norm(before)*before
                if self.cfg.magnus_kg:
                    # Free-joint angular rates are local; translational forces are world-aligned.
                    omega = np.empty(3)
                    mujoco.mju_rotVecQuat(omega, spin, self.ball.qpos[3:])
                    self.ball.qfrc_applied[:3] += self.cfg.magnus_kg*np.cross(omega, before)
            mujoco.mj_step(m, d)
            self.tick += 1
            if (any(w.number for w in d.warning) or not np.isfinite(d.qvel).all()
                    or not np.isfinite(d.qpos).all() or not np.isfinite(d.qacc).all()
                    or abs(d.time-self.tick*m.opt.timestep) > 1e-8):
                raise RuntimeError('Invalid baseball simulation state or clock')
            # mj_step leaves contacts at the pre-integration configuration.
            current = {}
            for contact in d.contact:
                if self.ball_id not in contact.geom:
                    continue
                other = int(sum(contact.geom)-self.ball_id)
                if other not in self.active:
                    event = dict(geom=m.geom(other).name or f'geom_{other}',
                                 bat=bool(m.geom_bodyid[other] == self.bat_id),
                                 start_s=d.time-m.opt.timestep, incoming_m_s=before.tolist(),
                                 position_m=contact.pos.tolist(), penetration_m=0., end_s=None)
                    self.events.append(event)
                    self.active[other] = event
                event = current[other] = self.active[other]
                event['penetration_m'] = max(event['penetration_m'], -float(contact.dist))
            for other, event in self.active.items():
                if other not in current:
                    event.update(end_s=d.time-m.opt.timestep, outgoing_m_s=before.tolist(),
                                 spin_body_rad_s=spin.tolist(), pivot_rad_s=rate)
            self.active = current
            if self.tick % self.log_stride == 0:
                self._sample()
        except (RuntimeError, ValueError):
            d.ctrl[:] = 0
            raise
