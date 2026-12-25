"""Live physics controllers for the same configured M1/M2 experiments."""
from pathlib import Path
import mujoco
import numpy as np
import yaml
from .model import ROOT, load_model, reset_data, control_stride
from .variants import load_variant, arm_joints
from ..kinematics.ik import solve_position_ik
from ..control.trajectory import quintic_blend
from ..control.joint_pd import joint_pd, gravity_torque, require_torque_motors


class LiveExperiment:
    def __init__(self, task="fixed-base-reach", trial=0, gravity_compensation=True,
                 config: Path | None = None):
        if task not in ("smoke", "fixed-base-reach", "joint-pd"):
            raise ValueError("Unknown live task")
        self.task = task
        self.gravity_compensation = gravity_compensation
        self.trial = trial
        self.cfg = {}
        if task == "smoke":
            self.model = load_model()
            self.stride = 1
        else:
            filename = "reaching.yaml" if task == "fixed-base-reach" else "joint_pd.yaml"
            self.cfg = yaml.safe_load((config or ROOT / "configs" / filename).read_text())
            self.model = load_variant("fixed-position" if task == "fixed-base-reach" else "fixed-torque")
            self.model.opt.timestep = self.cfg["physics_dt_s"]
            self.stride = control_stride(self.model.opt.timestep, self.cfg["control_dt_s"])
        self.data = reset_data(self.model)
        self.scratch = mujoco.MjData(self.model)
        self.qids = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.vids = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("stand").id)
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.target = None
        self.initial = self.data.qpos[self.qids].copy()
        if self.task == "fixed-base-reach":
            offsets = self.cfg["target_offsets_m"]
            if not 0 <= self.trial < len(offsets):
                raise ValueError(f"trial must be between 0 and {len(offsets)-1}")
            self.target = self.data.site_xpos[self.model.site("left_hand").id].copy() + offsets[self.trial]
            result = solve_position_ik(self.model, self.data.qpos, "left_hand", self.target, arm_joints(),
                                       tolerance=self.cfg["ik_tolerance_m"])
            if not result.success:
                raise ValueError(f"Live target rejected by IK: {result.reason}")
            self.offset = result.q[self.qids] - self.initial
        elif self.task == "joint-pd":
            require_torque_motors(self.model)
            self.offset = np.zeros(self.model.nu)
            self.offset[self.model.actuator(self.cfg["joint"]).id] = self.cfg["target_offset_rad"]

    def step(self):
        model, data = self.model, self.data
        if self.task != "smoke" and self.step_count % self.stride == 0:
            blend, derivative = quintic_blend(data.time, self.cfg["trajectory_duration_s"])
            q_ref = self.initial + blend * self.offset
            if self.task == "fixed-base-reach":
                data.ctrl[:] = q_ref
            else:
                ff = gravity_torque(model, data.qpos, self.scratch)[self.vids] if self.gravity_compensation else None
                data.ctrl[:] = joint_pd(data.qpos[self.qids], data.qvel[self.vids], q_ref,
                                        derivative*self.offset, self.cfg["kp_nm_per_rad"],
                                        self.cfg["kd_nm_s_per_rad"], model.actuator_ctrlrange, ff).torque
        mujoco.mj_step(model, data)
        self.step_count += 1
        mujoco.mj_forward(model, data)
        if not all(np.isfinite(x).all() for x in (data.qpos, data.qvel, data.qacc)):
            raise RuntimeError("Nonfinite state in live experiment")
        if not np.isclose(data.time, self.step_count * model.opt.timestep, rtol=0, atol=1e-7):
            raise RuntimeError("Unexpected simulator time reset")
