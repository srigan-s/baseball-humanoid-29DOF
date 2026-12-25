"""World-aligned site Jacobians; rows are [linear velocity, angular velocity]."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def site_jacobian(model, data, frame: str) -> np.ndarray:
    site = model.site(frame).id
    linear, angular = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, linear, angular, site)
    return np.vstack((linear, angular))


def finite_difference_jacobian(model, data, frame: str, epsilon=1e-6) -> np.ndarray:
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    site = model.site(frame).id
    result = np.zeros((6, model.nv))
    plus, minus = mujoco.MjData(model), mujoco.MjData(model)
    for i in range(model.nv):
        tangent = np.zeros(model.nv)
        tangent[i] = 1.0
        plus.qpos[:] = data.qpos
        minus.qpos[:] = data.qpos
        mujoco.mj_integratePos(model, plus.qpos, tangent, epsilon)
        mujoco.mj_integratePos(model, minus.qpos, tangent, -epsilon)
        mujoco.mj_forward(model, plus)
        mujoco.mj_forward(model, minus)
        result[:3, i] = (plus.site_xpos[site] - minus.site_xpos[site]) / (2 * epsilon)
        rotation_delta = plus.site_xmat[site].reshape(3, 3) @ minus.site_xmat[site].reshape(3, 3).T
        result[3:, i] = Rotation.from_matrix(rotation_delta).as_rotvec() / (2 * epsilon)
    return result


def wrench_to_generalized_force(jacobian, wrench) -> np.ndarray:
    jacobian, wrench = np.asarray(jacobian), np.asarray(wrench)
    if jacobian.ndim != 2 or jacobian.shape[0] != 6 or wrench.shape != (6,):
        raise ValueError("Expected (6,nv) Jacobian and [Fx,Fy,Fz,Mx,My,Mz] wrench")
    if not np.isfinite(jacobian).all() or not np.isfinite(wrench).all():
        raise ValueError("Jacobian and wrench must be finite")
    return jacobian.T @ wrench
