"""Load the pinned upstream model without editing its assets."""
from pathlib import Path
import os
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSETS = Path(os.environ.get("HUMANOID_WBC_ASSETS", ROOT / "assets"))
REVISION = "0b8773ab17a2472e819ac366cd9f73d4df352435"


def load_model(timestep: float = 0.002) -> mujoco.MjModel:
    if not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("Physics timestep must be finite and positive")
    path = ASSETS / "vendor/unitree_g1/scene.xml"
    if not path.is_file():
        raise FileNotFoundError(f"G1 assets missing at {path}; use the source checkout or set HUMANOID_WBC_ASSETS")
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = timestep
    return model


def reset_data(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    return data


def control_stride(physics_dt: float, control_dt: float) -> int:
    if not np.isfinite([physics_dt, control_dt]).all() or physics_dt <= 0 or control_dt <= 0:
        raise ValueError("Timesteps must be finite and positive")
    ratio = control_dt / physics_dt
    stride = round(ratio)
    if stride < 1 or not np.isclose(ratio, stride, rtol=0, atol=1e-10):
        raise ValueError("Control period must be an integral multiple of physics timestep")
    return stride


def metadata(model: mujoco.MjModel) -> dict:
    joints = [{"id": i, "name": model.joint(i).name, "type": int(model.jnt_type[i]),
               "qpos_address": int(model.jnt_qposadr[i]), "dof_address": int(model.jnt_dofadr[i]),
               "limited": bool(model.jnt_limited[i]), "range": model.jnt_range[i].tolist()}
              for i in range(model.njnt)]
    actuators = [{"id": i, "name": model.actuator(i).name,
                  "joint_id": int(model.actuator_trnid[i, 0]),
                  "transmission_type": int(model.actuator_trntype[i]),
                  "gain_type": int(model.actuator_gaintype[i]),
                  "bias_type": int(model.actuator_biastype[i]),
                  "gain_parameters": model.actuator_gainprm[i].tolist(),
                  "bias_parameters": model.actuator_biasprm[i].tolist(),
                  "gear": model.actuator_gear[i].tolist(),
                  "control_limited": bool(model.actuator_ctrllimited[i]),
                  "control_range": model.actuator_ctrlrange[i].tolist(),
                  "force_limited": bool(model.actuator_forcelimited[i]),
                  "force_range": model.actuator_forcerange[i].tolist()}
                 for i in range(model.nu)]
    return {"upstream_revision": REVISION, "mujoco_version": mujoco.__version__,
            "nq": model.nq, "nv": model.nv, "nu": model.nu,
            "physics_dt_s": model.opt.timestep, "physics_hz": 1 / model.opt.timestep,
            "gravity_m_s2": model.opt.gravity.tolist(), "quaternion_order": "wxyz",
            "joints": joints, "actuators": actuators,
            "bodies": [{"id": i, "name": model.body(i).name} for i in range(model.nbody)],
            "sites": [{"id": i, "name": model.site(i).name} for i in range(model.nsite)],
            "collision_geoms": [{"id": i, "name": model.geom(i).name,
                                  "body_id": int(model.geom_bodyid[i]),
                                  "type": int(model.geom_type[i]),
                                  "friction": model.geom_friction[i].tolist()}
                                 for i in range(model.ngeom)
                                 if model.geom_contype[i] or model.geom_conaffinity[i]],
            "reference_qpos": reset_data(model).qpos.tolist()}


def smoke(steps: int = 1000) -> dict:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    model = load_model()
    data = reset_data(model)
    start_height = float(data.xpos[model.body("pelvis").id, 2])
    for step in range(steps):
        mujoco.mj_step(model, data)
        if not all(np.isfinite(x).all() for x in (data.qpos, data.qvel, data.qacc, data.ctrl)):
            raise RuntimeError(f"Nonfinite simulation state at step {step + 1}")
        if not np.isclose(data.time, (step + 1) * model.opt.timestep, rtol=0, atol=1e-8):
            raise RuntimeError("Simulator reset or lost deterministic simulation time")
    mujoco.mj_forward(model, data)
    warnings = [int(w.number) for w in data.warning]
    if any(warnings):
        raise RuntimeError(f"MuJoCo warnings during smoke test: {warnings}")
    return {"steps": steps, "simulated_seconds": float(data.time), "finite_state": True,
            "nq": model.nq, "nv": model.nv, "nu": model.nu,
            "physics_dt_s": model.opt.timestep, "warning_counts": warnings,
            "initial_pelvis_height_m": start_height,
            "final_pelvis_height_m": float(data.xpos[model.body("pelvis").id, 2]),
            "mode": "upstream position actuators holding stand keyframe; no balance controller",
            "standing_validated": False}
