"""M17 rigid-object references and coupled differential arm IK."""
import mujoco
import numpy as np
import osqp
from scipy import sparse

from .motion import Pose, TrajectoryPoint, hand_pose, quintic
from ..estimation.so3 import exp, log, skew
from ..kinematics.jacobian import site_jacobian
from ..simulation.variants import arm_joints


READY = Pose([.34, 0., .875], exp([np.pi/2, 0., 0.]))
GRASPS = {
    'left': Pose([0., .08, 0.], READY.rotation.T@exp([0., 0., -.9])),
    'right': Pose([0., .21, 0.], READY.rotation.T@exp([0., 0., .9])),
}
SPEED = 1.5


def compose(parent, child):
    return Pose(parent.position+parent.rotation@child.position, parent.rotation@child.rotation)


def error(target, actual):
    return np.r_[target.position-actual.position, log(target.rotation@actual.rotation.T)]


class GripMotion:
    """Solve IK on a nominal copy; only the inverse-dynamics QP drives the plant."""
    ready = READY
    arm_seed = (-.4, .25, -.5, .1, 0, 0, 0, -.4, -.25, .5, .1, 0, 0, 0)

    def __init__(self, model, data, period):
        self.model = model
        self.dt = period
        ids = [model.joint(name).id for side in GRASPS for name in arm_joints(side)]
        self.q = model.jnt_qposadr[ids]
        self.v = model.jnt_dofadr[ids]
        self.lower, self.upper = model.jnt_range[ids].T
        self.plan = mujoco.MjData(model)
        self.plan.qpos[:] = data.qpos
        self.plan.qpos[self.q] = self.arm_seed
        for _ in range(100):
            j, e = self.linearize(self.ready)
            if np.max(abs(e)) < 1e-7:
                break
            dq = j.T@np.linalg.solve(j@j.T+.02**2*np.eye(12), e)
            q = self.plan.qpos[self.q]+dq/max(1., np.max(abs(dq))/.15)
            self.plan.qpos[self.q] = np.clip(q, self.lower, self.upper)
        else:
            raise RuntimeError('Cannot initialize two-hand grasp')
        self.curve = quintic(np.zeros(6), np.array([.02, -.055, .035, .14, .08, -.10]),
                             np.zeros(6), np.zeros(6), 2.)

    def linearize(self, bat):
        mujoco.mj_forward(self.model, self.plan)
        j = np.vstack([site_jacobian(self.model, self.plan, s+'_hand')[:, self.v] for s in GRASPS])
        e = np.concatenate([error(compose(bat, grip), hand_pose(self.plan, s))
                            for s, grip in GRASPS.items()])
        return j, e

    def advance(self, bat):
        j, e = self.linearize(bat)
        left = hand_pose(self.plan, 'left')
        right = hand_pose(self.plan, 'right')
        relative = GRASPS['left'].rotation.T
        offset = left.rotation@relative@(GRASPS['right'].position-GRASPS['left'].position)
        desired = Pose(left.position+offset, left.rotation@relative@GRASPS['right'].rotation)
        # Transport the left twist to the upper grasp before subtracting it.
        closure = j[6:]-j[:6]
        closure[:3] += skew(offset)@j[3:6]
        correction = error(desired, right)
        q = self.plan.qpos[self.q]
        lo = np.maximum(self.lower-q, -SPEED*self.dt)
        hi = np.minimum(self.upper-q, SPEED*self.dt)
        solver = osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(j.T@j+.002**2*np.eye(14)), q=-j.T@e,
                     A=sparse.csc_matrix(np.vstack([closure, np.eye(14)])),
                     l=np.r_[correction, lo], u=np.r_[correction, hi],
                     eps_abs=1e-8, eps_rel=1e-8, verbose=False, polishing=True)
        result = solver.solve(raise_error=False)
        if result.info.status != 'solved':
            raise RuntimeError('Grasp IK: '+result.info.status)
        dq = result.x
        if (not np.isfinite(dq).all() or np.any(dq < lo-1e-7) or np.any(dq > hi+1e-7)
                or np.max(abs(closure@dq-correction)) > 1e-6
                or np.max(abs(j@dq-e)) > .001):
            raise RuntimeError('Infeasible grasp increment')
        self.plan.qpos[self.q] = q+dq

    def reference(self, time):
        t = np.clip(min(time-.5, 5.-time), 0., 2.)
        value = self.curve(t)
        rate = self.curve(t, nu=1)*(1 if time < 2.75 else -1)
        acc = self.curve(t, nu=2)
        return value, rate, acc

    def command(self, time):
        value, rate, acc = self.reference(time)
        # Rotation is about one fixed world axis throughout this quintic.
        bat = Pose(self.ready.position+value[:3], exp(value[3:])@self.ready.rotation)
        return bat, self.hand_targets(time, bat, rate, acc)

    @staticmethod
    def hand_targets(time, bat, rate, acc):
        points = {}
        for side, grip in GRASPS.items():
            pose = compose(bat, grip)
            offset = pose.position-bat.position
            tangent = np.cross(rate[3:], offset)
            velocity = rate[:3]+tangent
            acceleration = acc[:3]+np.cross(acc[3:], offset)+np.cross(rate[3:], tangent)
            points[side] = TrajectoryPoint(time, pose, np.r_[velocity, rate[3:]],
                                           np.r_[acceleration, acc[3:]])
        return points

    def update(self, data, reference):
        bat, points = self.command(data.time)
        self.advance(bat)
        reference[self.q] = self.plan.qpos[self.q]
        return points
