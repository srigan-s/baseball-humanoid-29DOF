from pathlib import Path
import mujoco
import numpy as np
import yaml
from ..simulation.model import ROOT, reset_data, control_stride
from ..simulation.variants import load_variant
from ..control.joint_pd import joint_pd, require_torque_motors, gravity_torque
from ..control.trajectory import quintic_blend
from ..telemetry.files import pyplot, write_json, write_csv


def run(output: Path, config: Path | None = None) -> dict:
    cfg = yaml.safe_load((config or ROOT / "configs/joint_pd.yaml").read_text())
    model = load_variant("fixed-torque", output / "fixed-torque.xml")
    model.opt.timestep = cfg["physics_dt_s"]
    require_torque_motors(model)
    stride = control_stride(model.opt.timestep, cfg["control_dt_s"])
    joints = model.actuator_trnid[:, 0]
    qids, vids = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    aid = model.actuator(cfg["joint"]).id
    limits = model.actuator_ctrlrange.copy()
    results = []
    plt = pyplot()
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for compensated in (False, True):
        data, scratch = reset_data(model), mujoco.MjData(model)
        initial = data.qpos[qids].copy()
        offset = np.zeros(model.nu)
        offset[aid] = cfg["target_offset_rad"]
        rows, saturation_count, max_violation = [], 0, 0.
        command = None
        steps = round(cfg["duration_s"] / model.opt.timestep)
        for step in range(steps + 1):
            mujoco.mj_forward(model, data)
            blend, derivative = quintic_blend(data.time, cfg["trajectory_duration_s"])
            q_ref, v_ref = initial + blend * offset, derivative * offset
            if step % stride == 0:
                ff = gravity_torque(model, data.qpos, scratch)[vids] if compensated else None
                command = joint_pd(data.qpos[qids], data.qvel[vids], q_ref, v_ref,
                                   cfg["kp_nm_per_rad"], cfg["kd_nm_s_per_rad"], limits, ff)
                data.ctrl[:] = command.torque
                saturation_count += int(np.count_nonzero(command.saturated))
            error = data.qpos[qids] - q_ref
            violation = max(float(np.max(model.jnt_range[joints, 0] - data.qpos[qids])),
                            float(np.max(data.qpos[qids] - model.jnt_range[joints, 1])), 0.)
            max_violation = max(violation, max_violation)
            rows.append([data.time, data.qpos[qids[aid]], q_ref[aid], error[aid],
                         command.torque[aid], command.requested[aid],
                         *data.qpos[qids], *data.ctrl])
            if step == steps:
                break
            mujoco.mj_step(model, data)
            if not all(np.isfinite(x).all() for x in (data.qpos, data.qvel, data.qacc)):
                raise RuntimeError("Nonfinite torque-control simulation")
        rows = np.asarray(rows)
        settled = rows[:, 0] >= cfg["duration_s"] - cfg["settled_window_s"] - 1e-10
        rmse = float(np.sqrt(np.mean(rows[settled, 3]**2)))
        warnings = [int(w.number) for w in data.warning]
        label = "pd_gravity" if compensated else "pd"
        entry = {"controller": label, "settled_rmse_rad": rmse,
                 "trajectory_rmse_rad": float(np.sqrt(np.mean(rows[:, 3]**2))),
                 "max_command_nm": float(np.max(np.abs(rows[:, 6 + model.nu:]))),
                 "saturated_actuator_samples": saturation_count, "max_joint_limit_violation_rad": max_violation,
                 "warning_counts": warnings, "simulated_seconds": float(data.time)}
        results.append(entry)
        names = [model.actuator(i).name for i in range(model.nu)]
        write_csv(output / f"{label}.csv", ["time_s", "q_rad", "q_ref_rad", "error_rad", "torque_nm", "requested_nm"]
                  + [n + "_rad" for n in names] + [n + "_nm" for n in names], rows)
        axes[0].plot(rows[:, 0], rows[:, 1], label=label)
        axes[1].plot(rows[:, 0], rows[:, 3], label=label)
    axes[0].plot(rows[:, 0], rows[:, 2], "k--", label="reference")
    axes[0].set(ylabel="shoulder pitch (rad)", title="Fixed-base torque PD comparison")
    axes[1].set(xlabel="simulation time (s)", ylabel="tracking error (rad)")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.2)
    figure.savefig(output / "joint_pd.png", dpi=160)
    plt.close(figure)
    passed = (results[1]["settled_rmse_rad"] < cfg["compensated_rmse_limit_rad"]
              and results[1]["settled_rmse_rad"] < results[0]["settled_rmse_rad"]
              and all(not any(r["warning_counts"]) and r["max_joint_limit_violation_rad"] <= cfg["joint_limit_tolerance_rad"] for r in results))
    result = {"task": "joint-pd", "variant": "fixed-torque", "config": cfg,
              "trials": results, "passed": bool(passed),
              "limitations": "One fixed-base shoulder trajectory; gravity bias excludes velocity bias and friction"}
    write_json(output / "summary.json", result)
    return result
