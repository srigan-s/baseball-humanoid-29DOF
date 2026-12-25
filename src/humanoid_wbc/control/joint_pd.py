"""Torque PD; inputs radians/rad/s, output Nm for unity-gear hinge motors."""
from dataclasses import dataclass
import mujoco
import numpy as np


@dataclass(frozen=True)
class TorqueCommand:
    torque: np.ndarray
    requested: np.ndarray
    saturated: np.ndarray


def joint_pd(q, v, q_ref, v_ref, kp, kd, limits, feedforward=None) -> TorqueCommand:
    q, v, q_ref, v_ref = [np.asarray(x, dtype=float) for x in (q, v, q_ref, v_ref)]
    if q.ndim != 1 or any(x.shape != q.shape for x in (v, q_ref, v_ref)):
        raise ValueError("q, v and references must be matching vectors")
    kp, kd = np.broadcast_to(kp, q.shape), np.broadcast_to(kd, q.shape)
    limits = np.asarray(limits, dtype=float)
    ff = np.zeros_like(q) if feedforward is None else np.asarray(feedforward, dtype=float)
    if limits.shape != (len(q), 2) or ff.shape != q.shape:
        raise ValueError("Expected (n,2) torque limits and (n,) feedforward")
    if not all(np.isfinite(x).all() for x in (q, v, q_ref, v_ref, kp, kd, limits, ff)):
        raise ValueError("PD inputs must be finite")
    if np.any(kp < 0) or np.any(kd < 0) or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Gains must be nonnegative and torque limits ordered")
    requested = kp * (q_ref - q) + kd * (v_ref - v) + ff
    torque = np.clip(requested, limits[:, 0], limits[:, 1])
    return TorqueCommand(torque, requested, torque != requested)


def require_torque_motors(model) -> None:
    """Reject position/velocity actuators and non-unity transmissions."""
    if (np.any(model.actuator_gaintype != mujoco.mjtGain.mjGAIN_FIXED)
            or np.any(model.actuator_biastype != mujoco.mjtBias.mjBIAS_NONE)
            or np.any(model.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE)
            or not np.allclose(model.actuator_gainprm[:, 0], 1)
            or not np.allclose(model.actuator_gear[:, 0], 1)
            or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
            or np.any(model.jnt_type[model.actuator_trnid[:, 0]] != mujoco.mjtJoint.mjJNT_HINGE)
            or not np.all(model.actuator_ctrllimited)):
        raise ValueError("This controller requires explicit unity-gear limited torque motors")


def gravity_torque(model, q, scratch=None) -> np.ndarray:
    """Generalized gravity bias with velocity zero; not full inverse dynamics."""
    data = mujoco.MjData(model) if scratch is None else scratch
    data.qpos[:] = q
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    return data.qfrc_bias.copy()
