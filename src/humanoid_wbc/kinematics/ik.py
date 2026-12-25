"""Damped position or pose IK on an explicit scalar-joint subset."""
from dataclasses import dataclass
import mujoco
import numpy as np
from .jacobian import site_jacobian
from ..estimation.so3 import log


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray
    success: bool
    iterations: int
    error_m: float
    reason: str


def solve_position_ik(model, q_initial, frame, target, joint_names, *,
                      damping=0.03, max_step=0.15, tolerance=1e-4, max_iterations=200,
                      orientation=None) -> IKResult:
    target = np.asarray(target, dtype=float)
    q = np.asarray(q_initial, dtype=float).copy()
    if target.shape != (3,) or q.shape != (model.nq,) or not np.isfinite(target).all() or not np.isfinite(q).all():
        raise ValueError("Expected finite target (3,) and configuration (nq,)")
    if not np.isfinite([damping, max_step, tolerance]).all() or min(damping, max_step, tolerance) <= 0:
        raise ValueError("Damping, step and tolerance must be positive")
    if not isinstance(max_iterations, int) or max_iterations < 1 or not joint_names or len(set(joint_names)) != len(joint_names):
        raise ValueError("Use positive iterations and distinct selected joints")
    joints = [model.joint(name).id for name in joint_names]
    if any(model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE for j in joints):
        raise ValueError("IK subset must contain hinge joints only")
    qids, vids = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    lower = np.where(model.jnt_limited[joints], model.jnt_range[joints, 0], -np.inf)
    upper = np.where(model.jnt_limited[joints], model.jnt_range[joints, 1], np.inf)
    q[qids] = np.clip(q[qids], lower, upper)
    data = mujoco.MjData(model)
    site = model.site(frame).id
    if orientation is not None:
        orientation = np.asarray(orientation, float)
        if (orientation.shape != (3,3) or not np.isfinite(orientation).all()
                or not np.allclose(orientation.T@orientation, np.eye(3), atol=1e-7)
                or np.linalg.det(orientation) < 0):
            raise ValueError('Expected SO(3) target')

    def residual():
        position = target - data.site_xpos[site]
        if orientation is None:
            return position
        return np.r_[position, .2*log(orientation@data.site_xmat[site].reshape(3,3).T)]

    reason = "iteration_limit"
    for iteration in range(max_iterations + 1):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        error = residual()
        error_norm = float(np.linalg.norm(error))
        if error_norm <= tolerance:
            return IKResult(q, True, iteration, float(np.linalg.norm(error[:3])), "converged")
        if iteration == max_iterations:
            break
        jac = site_jacobian(model, data, frame)[:len(error), vids]
        jac[3:] *= .2
        delta = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(len(error)), error)
        delta *= min(1.0, max_step / max(np.linalg.norm(delta), 1e-15))
        improved = False
        for scale in (1, 0.5, 0.25, 0.125, 0.0625):
            trial = q.copy()
            trial[qids] = np.clip(q[qids] + scale * delta, lower, upper)
            data.qpos[:] = trial
            mujoco.mj_forward(model, data)
            if np.linalg.norm(residual()) < error_norm - 1e-12:
                q = trial
                improved = True
                break
        if not improved:
            reason = "stalled_or_unreachable"
            break
    return IKResult(q, False, iteration, float(np.linalg.norm(error[:3])), reason)
