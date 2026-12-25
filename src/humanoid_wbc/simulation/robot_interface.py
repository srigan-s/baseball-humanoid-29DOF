"""Named state, pose and actuation interfaces with explicit dimensions."""
from dataclasses import dataclass
import mujoco
import numpy as np


@dataclass(frozen=True)
class RobotState:
    q: np.ndarray
    v: np.ndarray
    timestamp: float


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    rotation: np.ndarray  # local-to-world rotation matrix


class RobotInterface:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.frames = {model.site(i).name: i for i in range(model.nsite)}
        self.actuators = {model.actuator(i).name: i for i in range(model.nu)}

    def state(self, data: mujoco.MjData) -> RobotState:
        return RobotState(data.qpos.copy(), data.qvel.copy(), float(data.time))

    def pose(self, data: mujoco.MjData, frame: str) -> Pose:
        site = self.frames[frame]
        return Pose(data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy())

    def actuation_matrix(self) -> np.ndarray:
        """Generalized force = B @ actuator force (not position control input).

        This deliberately supports only the pinned model's scalar hinge joint
        transmissions, avoiding a misleading general actuator inverse.
        """
        model = self.model
        matrix = np.zeros((model.nv, model.nu))
        for aid in range(model.nu):
            jid = int(model.actuator_trnid[aid, 0])
            if (model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_JOINT
                    or model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE):
                raise ValueError("Only scalar hinge joint transmissions are supported")
            matrix[model.jnt_dofadr[jid], aid] = model.actuator_gear[aid, 0]
        return matrix

    def project_generalized_force(self, force: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return least-squares actuator forces and unactuated residual.

        No torque/force bounds are imposed here; this is a mapping, not control.
        """
        force = np.asarray(force, dtype=float)
        if force.shape != (self.model.nv,) or not np.isfinite(force).all():
            raise ValueError("Expected a finite nv-dimensional generalized force")
        matrix = self.actuation_matrix()
        actuator_force = np.linalg.lstsq(matrix, force, rcond=None)[0]
        return actuator_force, force - matrix @ actuator_force
