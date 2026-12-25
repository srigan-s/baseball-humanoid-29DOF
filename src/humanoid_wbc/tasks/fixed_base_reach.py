from pathlib import Path
import mujoco
import numpy as np
import yaml
from ..simulation.model import ROOT, reset_data, control_stride
from ..simulation.variants import load_variant, arm_joints
from ..kinematics.ik import solve_position_ik
from ..control.trajectory import quintic_blend
from ..telemetry.files import pyplot, write_csv, write_json


def run(output: Path, config: Path | None = None) -> dict:
    cfg = yaml.safe_load((config or ROOT / "configs/reaching.yaml").read_text())
    model = load_variant("fixed-position", output / "fixed-position.xml")
    model.opt.timestep = cfg["physics_dt_s"]
    stride = control_stride(model.opt.timestep, cfg["control_dt_s"])
    site = model.site("left_hand").id
    qids = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    plt = pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    results = []
    for trial, offset in enumerate(cfg["target_offsets_m"]):
        data = reset_data(model)
        initial = data.qpos.copy()
        target = data.site_xpos[site].copy() + offset
        solution = solve_position_ik(model, initial, "left_hand", target, arm_joints(),
                                     tolerance=cfg["ik_tolerance_m"])
        entry = {"trial": trial, "target_m": target.tolist(), "ik_success": solution.success,
                 "ik_error_m": solution.error_m, "ik_reason": solution.reason}
        if not solution.success:
            entry["passed"] = False
            results.append(entry)
            continue
        duration = cfg["trajectory_duration_s"] + cfg["settling_duration_s"]
        steps = round(duration / model.opt.timestep)
        rows = []
        for step in range(steps + 1):
            mujoco.mj_forward(model, data)
            p = data.site_xpos[site].copy()
            error = np.linalg.norm(p - target)
            rows.append([data.time, *p, *target, error, *data.qpos])
            if step == steps:
                break
            if step % stride == 0:
                blend, _ = quintic_blend(data.time, cfg["trajectory_duration_s"])
                data.ctrl[:] = (initial + blend * (solution.q - initial))[qids]
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError("Nonfinite fixed-base reach simulation")
        rows = np.asarray(rows)
        warnings = [int(w.number) for w in data.warning]
        entry.update(final_error_m=float(rows[-1, 7]), warning_counts=warnings,
                     passed=bool(rows[-1, 7] <= cfg["tracking_tolerance_m"] and not any(warnings)),
                     simulated_seconds=float(data.time))
        write_csv(output / f"reach_{trial}.csv",
                  ["time_s", "hand_x_m", "hand_y_m", "hand_z_m", "target_x_m", "target_y_m", "target_z_m", "error_m"]
                  + [model.joint(i).name + "_rad" for i in range(model.njnt)], rows)
        axes[0].plot(rows[:, 0], rows[:, 7] * 1000, label=f"target {trial}")
        axes[1].plot(rows[:, 1], rows[:, 3], label=f"target {trial}")
        axes[1].scatter(target[0], target[2], marker="x", color="black")
        results.append(entry)
    axes[0].set(xlabel="simulation time (s)", ylabel="hand error (mm)", title="Fixed-base position servos")
    axes[0].axhline(cfg["tracking_tolerance_m"]*1000, color="black", linestyle=":", label="acceptance")
    axes[1].set(xlabel="world x (m)", ylabel="world z (m)", title="Hand path; crosses are targets")
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.2)
    figure.savefig(output / "reaching.png", dpi=160)
    plt.close(figure)
    result = {"task": "fixed-base-reach", "variant": "fixed-position", "physics_hz": 1/model.opt.timestep,
              "control_hz": 1/cfg["control_dt_s"], "config": cfg, "trials": results,
              "passed": all(entry["passed"] for entry in results),
              "limitations": "Pelvis, waist and legs welded; position IK only; no balance or collision-avoidance claim"}
    write_json(output / "summary.json", result)
    return result
