"""Matched closed-loop trials. Plant state is used only for scoring."""
from collections import Counter

import mujoco
import numpy as np

from ..control.balance import BalancePlanner
from ..control.lipm import recovery_time
from ..simulation.estimated import EstimatedExperiment
from ..telemetry.files import write_json


def trial(mode, seed, force_n):
    experiment = EstimatedExperiment(seed=seed)
    core = experiment.feedback.core
    planner = BalancePlanner(mode, core.com_reference)
    core.balance = planner
    model, data = experiment.model, experiment.data
    pelvis = model.body('pelvis').id
    torso = model.body('torso_link').id
    angle = np.random.default_rng(seed).uniform(0, 2*np.pi)
    force = force_n*np.array([np.cos(angle), np.sin(angle)])
    samples = []
    failure = None
    fell = False
    try:
        for tick in range(round(4/model.opt.timestep)):
            t = tick*model.opt.timestep
            data.xfrc_applied[torso,:2] = force if 1 <= t < 1.1 else 0.
            experiment.step()
            mujoco.mj_subtreeVel(model, data)
            error = np.linalg.norm(data.subtree_com[pelvis,:2]-planner.reference)
            speed = np.linalg.norm(data.subtree_linvel[pelvis,:2])
            tilt = np.arccos(np.clip(data.xmat[torso,8], -1., 1.))
            margin = np.minimum(planner.cop-planner.lower, planner.upper-planner.cop).min()
            slip = np.linalg.norm(data.site_xpos[core.sites,:2] -
                                  experiment.truth_initial_feet[:,:2], axis=1).max()
            samples.append((data.time, error, speed, tilt, margin, slip))
            if data.qpos[2] < .55 or tilt > .5:
                fell = True
                failure = 'Observed fall threshold'
                break
    except RuntimeError as exc:
        failure = str(exc)
    finally:
        data.xfrc_applied[torso,:] = 0.
    result = dict(mode=mode, seed=seed, force_xy_n=force.tolist(), force_n=force_n,
                  completed=failure is None, failure=failure, observed_fall=fell,
                  simulated_s=float(data.time), recovery_s=None, solves=planner.records)
    if samples:
        times, errors, speeds, tilts, margins, slips = np.asarray(samples).T
        result.update(com_rmse_m=float(np.sqrt(np.mean(errors**2))),
                      peak_torso_tilt_rad=float(tilts.max()),
                      min_command_margin_m=float(margins.min()), max_slip_m=float(slips.max()))
        if failure is None and force_n:
            result['recovery_s'] = recovery_time(times, np.c_[errors,speeds], 1.1,
                                                 .005, .01, .5)
    return result


def benchmark(output, seeds=5, seed_start=42):
    if seeds < 1:
        raise ValueError('Positive seed count required')
    trials, summary = [], []
    for force in (0., 5., 15., 30.):
        for mode in ('lqr', 'mpc'):
            group = [trial(mode, seed, force) for seed in range(seed_start, seed_start+seeds)]
            trials.extend(group)
            completed = [r for r in group if r['completed']]
            recovered = [r['recovery_s'] for r in completed if r['recovery_s'] is not None]
            solves = [s for r in group for s in r['solves']]
            row = dict(mode=mode, force_n=force, trials=seeds, completed=len(completed),
                       failures=dict(Counter(r['failure'] for r in group if r['failure'])),
                       observed_fall_rate=sum(r['observed_fall'] for r in group)/seeds,
                       recovered=len(recovered), mean_recovery_s=float(np.mean(recovered)) if recovered else None,
                       statuses=dict(Counter(s['status'] for s in solves)))
            if completed:
                row.update(mean_com_rmse_m=float(np.mean([r['com_rmse_m'] for r in completed])),
                           peak_torso_tilt_rad=max(r['peak_torso_tilt_rad'] for r in completed),
                           min_command_margin_m=min(r['min_command_margin_m'] for r in completed),
                           max_slip_m=max(r['max_slip_m'] for r in completed))
            if solves:
                row.update(feasible_rate=sum(s['feasible'] for s in solves)/len(solves),
                           mean_iterations=float(np.mean([s['iterations'] for s in solves])),
                           solve_us_p50_p95_p99=np.percentile([s['solve_us'] for s in solves],
                                                             [50,95,99]).tolist())
            summary.append(row)
    report = dict(seed_start=seed_start, horizon=BalancePlanner.horizon,
                  dt_s=BalancePlanner.dt, tolerance=BalancePlanner.tolerance, summary=summary)
    write_json(output/'trials.json', dict(trials=trials))
    write_json(output/'summary.json', report)
    return report
