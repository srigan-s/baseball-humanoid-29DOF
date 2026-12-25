from pathlib import Path
import numpy as np
import yaml
from ..simulation.model import ROOT
from ..control.lipm import LIPM, simulate_axis, recovery_time
from ..control.lqr import discrete_lqr
from ..telemetry.files import pyplot, write_csv, write_json


def run(output: Path, config: Path | None = None, backend="python") -> dict:
    cfg = yaml.safe_load((config or ROOT / "configs/lipm.yaml").read_text())
    if not np.isfinite(cfg["mass_kg"]) or cfg["mass_kg"] <= 0:
        raise ValueError("Mass must be finite and positive")
    model = LIPM(cfg["height_m"], cfg["gravity_m_s2"], cfg["dt_s"])
    a, b = model.discrete_matrices()
    q, r = np.diag(cfg["q_diagonal"]), np.array([[cfg["r"]]])
    gain, p, poles = discrete_lqr(a, b, q, r)
    plt = pyplot()
    figure, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, layout="constrained")
    results = []
    for axis, name in enumerate(("x", "y")):
        bounds = cfg[f"support_{name}_m"]
        for scenario in ("initial-offset", "impulse"):
            impulse = cfg["impulse_xy_ns"][axis] if scenario == "impulse" else 0.
            event_time = cfg["impulse_time_s"] if scenario == "impulse" else 0.
            for controlled in (False, True):
                label = "lqr" if controlled else "open-loop"
                sim = simulate_axis(model, [cfg["initial_xy_m"][axis], 0], gain, bounds,
                                    duration=cfg["duration_s"], impulse_time=cfg["impulse_time_s"],
                                    delta_velocity=impulse / cfg["mass_kg"], controlled=controlled, backend=backend)
                recovery = recovery_time(sim["time"], sim["state"], event_time,
                                         cfg["position_tolerance_m"], cfg["velocity_tolerance_m_s"], cfg["recovery_dwell_s"])
                final = sim["state"][-1]
                settled = abs(final[0]) <= cfg["position_tolerance_m"] and abs(final[1]) <= cfg["velocity_tolerance_m_s"]
                entry = {"axis": name, "scenario": scenario, "controller": label,
                         "impulse_ns": impulse, "recovery_time_s": recovery,
                         "final_position_m": float(final[0]), "final_velocity_m_s": float(final[1]),
                         "clipped_samples": int(np.count_nonzero(sim["clipped"])),
                         "max_abs_cop_m": float(np.max(np.abs(sim["cop"]))),
                         "recovered": bool(recovery is not None and settled)}
                results.append(entry)
                write_csv(output / f"{name}_{scenario}_{label}.csv",
                          ["time_s", "position_m", "velocity_m_s", "cop_m", "clipped"],
                          np.column_stack((sim["time"], sim["state"], sim["cop"], sim["clipped"])))
                if scenario == "impulse":
                    axes[0, axis].plot(sim["time"], sim["state"][:, 0], label=label)
                    if controlled:
                        axes[1, axis].plot(sim["time"], sim["state"][:, 0], label="CoM offset")
                        axes[2, axis].plot(sim["time"], sim["cop"], label="CoP")
        axes[0, axis].set(title=f"{name.upper()} axis: open vs closed loop", ylabel="offset (m), symlog", yscale="symlog")
        axes[1, axis].set(title="Controlled response to impulse", ylabel="offset (m)")
        axes[2, axis].set(xlabel="simulation time (s)", ylabel="CoP (m)")
        for bound in bounds:
            axes[2, axis].axhline(bound, color="black", linestyle=":")
        for row in range(3):
            axes[row, axis].axvline(cfg["impulse_time_s"], color="gray", linestyle="--", alpha=0.5)
            axes[row, axis].legend()
            axes[row, axis].grid(alpha=0.2)
    figure.savefig(output / "lipm.png", dpi=160)
    plt.close(figure)
    step_figure, step_axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, name in enumerate(("x", "y")):
        reference = cfg["reference_step_xy_m"][axis]
        sim = simulate_axis(model, [0., 0.], gain, cfg[f"support_{name}_m"],
                            duration=cfg["duration_s"], reference=reference, backend=backend)
        error_states = sim["state"] - [reference, 0.]
        recovery = recovery_time(sim["time"], error_states, 0., cfg["position_tolerance_m"],
                                 cfg["velocity_tolerance_m_s"], cfg["recovery_dwell_s"])
        results.append({"axis": name, "scenario": "reference-step", "controller": "lqr",
                        "reference_m": reference, "recovery_time_s": recovery,
                        "final_position_error_m": float(error_states[-1, 0]),
                        "final_velocity_m_s": float(error_states[-1, 1]),
                        "clipped_samples": int(np.count_nonzero(sim["clipped"])),
                        "recovered": bool(recovery is not None
                                          and abs(error_states[-1, 0]) <= cfg["position_tolerance_m"]
                                          and abs(error_states[-1, 1]) <= cfg["velocity_tolerance_m_s"])})
        write_csv(output / f"{name}_reference-step.csv", ["time_s", "position_m", "velocity_m_s", "cop_m", "clipped"],
                  np.column_stack((sim["time"], sim["state"], sim["cop"], sim["clipped"])))
        step_axes[axis].plot(sim["time"], sim["state"][:, 0], label="CoM")
        step_axes[axis].axhline(reference, linestyle="--", color="black", label="reference step at t=0")
        step_axes[axis].set(title=f"{name.upper()} reference step", xlabel="simulation time (s)", ylabel="position (m)")
        step_axes[axis].legend()
        step_axes[axis].grid(alpha=0.2)
    step_figure.savefig(output / "step_response.png", dpi=160)
    plt.close(step_figure)
    # Deliberately beyond the support region; demonstrate finite bounded control
    # without reporting recovery merely because the optimizer/controller ran.
    infeasible = simulate_axis(model, [0.3, 0.], gain, cfg["support_x_m"], duration=cfg["duration_s"], backend=backend)
    bad_recovery = recovery_time(infeasible["time"], infeasible["state"], 0.,
                                 cfg["position_tolerance_m"], cfg["velocity_tolerance_m_s"], cfg["recovery_dwell_s"])
    write_csv(output / "outside-support.csv", ["time_s", "position_m", "velocity_m_s", "cop_m", "clipped"],
              np.column_stack((infeasible["time"], infeasible["state"], infeasible["cop"], infeasible["clipped"])))
    result = {"task": "lipm", "backend": backend, "config": cfg, "gain": gain.tolist(), "riccati_matrix": p.tolist(),
              "open_loop_discrete_poles": np.linalg.eigvals(a).real.tolist(),
              "closed_loop_discrete_poles": [[float(x.real), float(x.imag)] for x in poles],
              "trials": results,
              "outside_support": {"initial_position_m": 0.3, "recovered": bad_recovery is not None,
                                  "clipped_samples": int(np.count_nonzero(infeasible["clipped"]))},
              "passed": bool(all(r["recovered"] for r in results if r["controller"] == "lqr")
                             and np.all(np.abs(poles) < 1) and bad_recovery is None),
              "limitations": "Isolated constant-height point mass; ideal CoP actuation; no G1 full-body standing validation"}
    write_json(output / "summary.json", result)
    return result
