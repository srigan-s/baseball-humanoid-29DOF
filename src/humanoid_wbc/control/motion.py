"""Estimated-state, fixed-foot hand motion with sampled kinematic screening."""
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import mujoco
import numpy as np
from scipy.interpolate import BPoly
from scipy.spatial.distance import cdist

from ..estimation.so3 import exp, log, right_jacobian
from ..kinematics.ik import solve_position_ik
from ..kinematics.jacobian import site_jacobian
from ..simulation.variants import arm_joints


class Status(str, Enum):
    IDLE = 'idle'
    ACTIVE = 'active'
    SUCCEEDED = 'succeeded'
    REJECTED = 'rejected'
    CANCELLED = 'cancelled'
    FAILED = 'failed'


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    rotation: np.ndarray

    def __post_init__(self):
        p, r = np.array(self.position, float), np.array(self.rotation, float)
        if (p.shape != (3,) or r.shape != (3,3) or not np.isfinite(p).all()
                or not np.isfinite(r).all() or not np.allclose(r.T@r, np.eye(3), atol=1e-7)
                or np.linalg.det(r) < 0):
            raise ValueError('Expected finite position and SO(3) orientation')
        object.__setattr__(self, 'position', p)
        object.__setattr__(self, 'rotation', r)


@dataclass(frozen=True)
class TaskGoal:
    arm: Literal['left', 'right', 'both']
    target: Pose
    duration_s: float = 2.
    tolerance_m: float = .01
    tolerance_rad: float = .05
    right_in_left: Pose | None = None

    def __post_init__(self):
        if self.arm not in ('left', 'right', 'both') or (self.arm == 'both') != (self.right_in_left is not None):
            raise ValueError('Both arms require a relative right-hand pose')
        limits = [self.duration_s, self.tolerance_m, self.tolerance_rad]
        if not np.isfinite(limits).all() or min(limits) <= 0:
            raise ValueError('Positive finite duration and tolerances required')

    def targets(self):
        if self.arm != 'both':
            return {self.arm: self.target}
        left, rel = self.target, self.right_in_left
        return {'left': left, 'right': Pose(left.position + left.rotation@rel.position,
                                           left.rotation@rel.rotation)}


@dataclass(frozen=True)
class TrajectoryPoint:
    time_s: float
    pose: Pose
    velocity: np.ndarray
    acceleration: np.ndarray


@dataclass(frozen=True)
class Limits:
    joint_speed: float = 1.5
    joint_acceleration: float = 4.
    linear_speed: float = .15
    linear_acceleration: float = .5
    angular_speed: float = 1.
    angular_acceleration: float = 3.
    min_singular: float = .002

    def __post_init__(self):
        values = list(vars(self).values())
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError('Positive finite motion limits required')


def hand_pose(data, side):
    site = data.site(side+'_hand')
    return Pose(site.xpos.copy(), site.xmat.reshape(3,3).copy())


def quintic(start, end, velocity, acceleration, duration):
    zero = np.zeros_like(end)
    return BPoly.from_derivatives([0., duration], [[start, velocity, acceleration],
                                                   [end, zero, zero]])


def splice(curve, initial):
    """Join the previous command to the new measured-state plan with C2 continuity."""
    duration = curve.x[-1]
    blend = duration/2
    knots = [0., blend, duration]
    return BPoly.from_derivatives(knots, [initial] + [
        [curve(t, nu=i) for i in range(3)] for t in knots[1:]])


class HandPath:
    def __init__(self, start, target, velocity, acceleration, previous, duration):
        self.rotation = start.rotation if previous is None else previous.pose.rotation
        self.curve = quintic(np.r_[start.position, log(start.rotation@self.rotation.T)],
                             np.r_[target.position, log(target.rotation@start.rotation.T)],
                             velocity, acceleration, duration)
        if previous is not None:
            # Rebase at the old desired rotation: log coordinates have identity
            # velocity and acceleration maps at zero.
            self.curve = splice(self.curve, [np.r_[previous.pose.position, np.zeros(3)],
                                             previous.velocity, previous.acceleration])

    def sample(self, t, now):
        value, rate, acc = (self.curve(t, nu=i) for i in range(3))
        v, dv = value[3:], rate[3:]
        # Spatial angular velocity uses the left Jacobian of the rotation vector.
        jac = right_jacobian(-v)
        h = 1e-5
        jdot = (right_jacobian(-v-h*dv)-right_jacobian(-v+h*dv))/(2*h)
        return TrajectoryPoint(now, Pose(value[:3], exp(v)@self.rotation),
                               np.r_[rate[:3], jac@dv], np.r_[acc[:3], jac@acc[3:]+jdot@dv])


def clearance(data, obstacles=()):
    """Inflated sphere chains; obstacles are world (center, radius) pairs."""
    arms = []
    for side in ('left', 'right'):
        points = [data.body(f'{side}_{name}_link').xpos
                  for name in ('shoulder_roll', 'elbow', 'wrist_yaw')]
        points.append(data.site(side+'_hand').xpos)
        arms.append(np.vstack([np.linspace(a,b,9) for a,b in zip(points,points[1:])]))
    both = np.vstack(arms)
    torso = data.body('torso_link')
    spine = torso.xpos + np.linspace(-.04,.22,10)[:,None]*torso.xmat.reshape(3,3)[:,2]
    distances = [cdist(*arms).min()-.10, both[:,2].min()-.05,
                 cdist(both,spine).min()-.13]
    for center, radius in obstacles:
        distances.append(np.linalg.norm(both-center, axis=1).min()-radius-.05)
    return float(min(distances))


class MotionPlanner:
    def __init__(self, model, limits=Limits(), obstacles=()):
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.limits = limits
        self.obstacles = tuple(obstacles)
        for center, radius in self.obstacles:
            if np.shape(center) != (3,) or not np.isfinite([*center,radius]).all() or radius <= 0:
                raise ValueError('Invalid sphere obstacle')
        self.status = Status.IDLE
        self.reason = ''
        self.paths = {}
        self.points = {}
        self.min_clearance = np.inf

    def plan(self, data, goal):
        targets = goal.targets()
        if self.paths and targets.keys() != self.paths.keys():
            raise ValueError('Cannot change arms while holding a pose')
        q = data.qpos.copy()
        joints = []
        starts = {}
        for side, target in targets.items():
            names = arm_joints(side)
            joints.extend(self.model.joint(n).id for n in names)
            frame = side+'_hand'
            solution = solve_position_ik(self.model, q, frame, target.position, names,
                                         orientation=target.rotation, damping=.005)
            if not solution.success:
                return self._reject('Unreachable pose')
            q = solution.q
            velocity = site_jacobian(self.model, data, frame)@data.qvel
            previous = self.paths[side].sample(self.elapsed(data.time), data.time) if self.paths else None
            acc = previous.acceleration if previous else np.zeros(6)
            starts[side] = (hand_pose(data, side), target, velocity, acc, previous)

        ids = self.model.jnt_qposadr[joints]
        dofs = self.model.jnt_dofadr[joints]
        duration = goal.duration_s
        limits = self.limits
        boundary = (data.qpos[ids], data.qvel[dofs], np.zeros(len(ids)))
        if self.paths:
            boundary = tuple(self.joint(self.elapsed(data.time), nu=i) for i in range(3))
        for _ in range(16):
            joint = quintic(boundary[0], q[ids], boundary[1], boundary[2], duration)
            paths = {s: HandPath(*args, duration) for s,args in starts.items()}
            # Bernstein derivative control points bound the entire segment.
            if (np.max(abs(joint.derivative().c)) <= limits.joint_speed
                    and np.max(abs(joint.derivative(2).c)) <= limits.joint_acceleration
                    and all(self._within_limits(p) for p in paths.values())):
                break
            duration *= 1.4
        else:
            return self._reject('Cannot retime within limits')
        low, high = self.model.jnt_range[joints].T
        if np.any(joint.c < low) or np.any(joint.c > high):
            return self._reject('Joint limit')
        scratch = self.scratch
        scratch.qpos[:] = data.qpos
        margin = clearance(data, self.obstacles)
        if margin <= 0:
            return self._reject('Collision at initial pose')
        columns = np.split(dofs,len(targets))
        for t in np.linspace(0., duration, 51):
            scratch.qpos[ids] = joint(t)
            mujoco.mj_forward(self.model, scratch)
            margin = min(margin, clearance(scratch, self.obstacles))
            if margin <= 0:
                return self._reject('Collision along joint path')
            for side, cols in zip(targets, columns):
                jac = site_jacobian(self.model, scratch, side+'_hand')[:,cols]
                if np.linalg.svd(jac, compute_uv=False)[-1] < limits.min_singular:
                    return self._reject('Near singularity')
                # The soft Cartesian task need not follow the posture interpolation.
                hand = paths[side].curve(t)[:3]
                for center, radius in self.obstacles:
                    margin = min(margin, float(np.linalg.norm(hand-center))-radius-.05)
                if margin <= 0:
                    return self._reject('Collision along Cartesian path')
        self.min_clearance = min(self.min_clearance, margin)
        self.start, self.duration = float(data.time), duration
        self.goal, self.paths, self.joint, self.ids = goal, paths, joint, ids
        self.status, self.reason = Status.ACTIVE, ''
        return True

    def _within_limits(self, path):
        v, a = (path.curve.derivative(i).c.reshape(-1,6) for i in (1,2))
        speed = np.linalg.norm(v[:,3:], axis=1).max()
        return (np.linalg.norm(v[:,:3], axis=1).max() <= self.limits.linear_speed
                and np.linalg.norm(a[:,:3], axis=1).max() <= self.limits.linear_acceleration
                and speed <= self.limits.angular_speed
                and np.linalg.norm(a[:,3:], axis=1).max()+.5*speed**2 <= self.limits.angular_acceleration)

    def elapsed(self, now):
        return np.clip(now-self.start, 0., self.duration)

    def _reject(self, reason):
        self.reason = reason
        if not self.paths:
            self.status = Status.REJECTED
        return False

    def cancel(self, data):
        if not self.paths:
            return
        # Brake to a measured-pose hold instead of dropping the QP task abruptly.
        poses = {s: hand_pose(data,s) for s in self.paths}
        relative = None
        if len(poses) == 2:
            left, right = poses['left'], poses['right']
            relative = Pose(left.rotation.T@(right.position-left.position),
                            left.rotation.T@right.rotation)
        stop = TaskGoal(self.goal.arm, next(iter(poses.values())), .5, right_in_left=relative)
        if not self.plan(data, stop):
            self.paths.clear()
            self.points.clear()
            self.status = Status.FAILED
            raise RuntimeError('Cannot plan cancellation: '+self.reason)
        self.status = Status.CANCELLED

    def update(self, data, reference):
        if not self.paths:
            return {}
        margin = clearance(data, self.obstacles)
        self.min_clearance = min(self.min_clearance, margin)
        if margin <= 0:
            self.status, self.reason = Status.FAILED, 'Estimated collision'
            raise RuntimeError(self.reason)
        t = self.elapsed(data.time)
        reference[self.ids] = self.joint(t)
        self.points = {s: p.sample(t, data.time) for s,p in self.paths.items()}
        if data.time >= self.start+self.duration and self.status == Status.ACTIVE:
            reached = all(np.linalg.norm(point.pose.position-hand_pose(data,s).position) <= self.goal.tolerance_m
                          and np.linalg.norm(log(point.pose.rotation@hand_pose(data,s).rotation.T)) <= self.goal.tolerance_rad
                          for s,point in self.points.items())
            if reached:
                self.status = Status.SUCCEEDED
            elif data.time > self.start+self.duration+.5:
                self.cancel(data)
                self.status, self.reason = Status.FAILED, 'Tracking timeout'
        return self.points
