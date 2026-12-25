"""CPU release matrix. Full runs use all configured seeds, without retries."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import importlib.metadata
import os
from pathlib import Path
import platform
import sys

import mujoco
import numpy as np
import json

from humanoid_wbc.control.balance import BalancePlanner
from humanoid_wbc.simulation.estimated import EstimatedExperiment,estimator_config
from humanoid_wbc.simulation.model import ROOT,REVISION
from humanoid_wbc.simulation.runtime import RuntimeExperiment
from humanoid_wbc.tasks.disturbance import PerturbedPlant
from humanoid_wbc.telemetry.files import pyplot,write_json


CONFIG = ROOT/'configs/release.json'
EXPECTED = {'imu_outage':'Stale IMU','solver_stop':'Standing QP: maximum iterations reached'}


def cases(cfg):
    yield from [('stand',mode) for mode in ('oracle','imu','eskf','cpp')]
    yield from [(f'reach_{i}','eskf') for i in range(3)]
    for x,y in cfg['pushes_n']:
        for mode in ('lqr','eskf'):
            yield f'push_{x}_{y}',mode
    yield from [(name,'eskf') for name in ('noise_bias','payload','imu_outage','solver_stop')]


def experiment(name,mode,seed,cfg):
    if name == 'cancel':
        return RuntimeExperiment('cancel',seed)
    if name == 'payload':
        return PerturbedPlant('payload',seed,False)
    settings = estimator_config()
    if name == 'noise_bias':
        for key in ('gyro_std','accel_std','gyro_bias_std','accel_bias_std'):
            settings['sensors'][key] *= cfg['noise_scale']
    if name == 'imu_outage':
        a,b = cfg['imu_dropout_s']
        settings['sensors']['dropout_windows'] = [dict(kind='imu',start=a,end=b)]
    reach = name.startswith('reach_')
    e = EstimatedExperiment(mode if mode in ('imu','oracle') else 'eskf',
                            'reach' if reach else 'stand',seed,settings,
                            trial=int(name[-1]) if reach else 0,
                            backend='cpp' if mode == 'cpp' else 'python')
    core = e.feedback.core
    core.balance = BalancePlanner('lqr' if mode == 'lqr' else 'mpc',core.com_reference)
    if name == 'solver_stop':
        core.max_iterations = 1
    return e


def evaluate(job):
    name,mode,seed,cfg = job
    e = experiment(name,mode,seed,cfg)
    m,d,core = e.model,e.data,e.feedback.core
    pelvis = m.body('pelvis').id
    dt = m.opt.timestep
    reach = name.startswith('reach_')
    duration = cfg['reach_s'] if reach or name == 'cancel' else cfg['stand_s']
    push = name.startswith('push_')
    force = [float(v) for v in name.split('_')[1:]] if push else [0.,0.]
    failure = None
    fell = False
    slip = violation = residual = squared = 0.
    settled = None
    applied = d.body('torso_link').xfrc_applied
    try:
        for tick in range(round(duration/dt)):
            active = cfg['push_start_s'] <= tick*dt < cfg['push_end_s']
            applied[:2] = force if active else 0.
            e.step()
            mujoco.mj_subtreeVel(m,d)
            error = np.linalg.norm(d.subtree_com[pelvis,:2]-core.com_reference[:2])
            squared += error**2
            speed = np.linalg.norm(d.subtree_linvel[pelvis,:2])
            if (d.time < cfg['push_end_s']-1e-9 or error > cfg['settle_position_m']
                    or speed > cfg['settle_velocity_m_s']):
                settled = None
            elif settled is None:
                settled = float(d.time)
            slip = max(slip,float(np.linalg.norm(d.site_xpos[core.sites,:2]-
                                                 e.truth_initial_feet[:,:2],axis=1).max()))
            violation = max(violation,float(np.max(d.ctrl-m.actuator_ctrlrange[:,1])),
                            float(np.max(m.actuator_ctrlrange[:,0]-d.ctrl)))
            if core.last is not None:
                residual = max(residual,float(core.residual))
            if d.qpos[2] < cfg['fall_height_m'] or d.body('pelvis').xmat[8] < np.cos(cfg['fall_tilt_rad']):
                fell = True
                failure = 'Observed fall threshold'
                break
    except (RuntimeError,ValueError) as exc:
        failure = str(exc)
    finally:
        applied[:] = 0.
        if name == 'cancel':
            e.close()
    hand = float(np.linalg.norm(d.site('left_hand').xpos-e.target)) if reach else None
    limits = (slip < cfg['max_slip_m'] and violation <= cfg['max_torque_violation_nm']
              and residual <= cfg['max_qp_residual'])
    success = failure is None and limits
    if name in EXPECTED:
        success = bool(limits and failure and failure.startswith(EXPECTED[name]) and not d.ctrl.any())
    elif push:
        success = bool(success and settled is not None and d.time-settled >= cfg['settle_dwell_s']-1e-9)
    elif reach:
        success = success and hand < cfg['max_hand_error_m']
    elif name == 'cancel':
        success = success and e.planner.status.value == 'cancelled' and e.pending is None
    return dict(case=name,mode=mode,seed=seed,passed=success,completed=failure is None,
                failure=failure,fall=fell,seconds=float(d.time),max_slip_m=slip,
                max_torque_violation_nm=violation,max_qp_residual=residual,hand_error_m=hand,
                com_rmse_m=float(np.sqrt(squared/e.step_count)) if e.step_count else None,
                estimator_p95_us=float(np.percentile(e.timings,95)*1e6) if e.timings else None)


def wilson(k,n):
    z = 1.95996398454
    p = k/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,center-half),min(1.,center+half)]


def summarize(rows):
    summary = []
    for name,mode in dict.fromkeys((r['case'],r['mode']) for r in rows):
        group = [r for r in rows if (r['case'],r['mode']) == (name,mode)]
        n = len(group)
        passed = sum(r['passed'] for r in group)
        complete = [r for r in group if r['completed']]
        item = dict(case=name,mode=mode,n=n,passed=passed,completed=len(complete),
                    ci95=wilson(passed,n),falls=sum(r['fall'] for r in group),
                    stops=dict(Counter(r['failure'] for r in group if r['failure'])),
                    failed_seeds=[r['seed'] for r in group if not r['passed']])
        for field in ('com_rmse_m','hand_error_m','estimator_p95_us'):
            values = [r[field] for r in complete if r[field] is not None]
            item['mean_'+field] = float(np.mean(values)) if values else None
        summary.append(item)
    return summary


def plot(summary,output):
    plt = pyplot()
    fig,ax = plt.subplots(figsize=(10,8),layout='constrained')
    for i,r in enumerate(summary):
        rate = r['passed']/r['n']
        ax.plot(r['ci95'],[i,i],color='#77869b',lw=2)
        ax.scatter(rate,i,color='#137960' if rate==1 else '#b24c27',s=50,zorder=3)
        ax.text(1.03,i,f"{r['passed']}/{r['n']}",va='center')
    labels = ['mpc' if r['case'].startswith('push_') and r['mode']=='eskf' else r['mode']
              for r in summary]
    ax.set_yticks(range(len(summary)),[f"{r['case']}   /   {label}" for r,label in zip(summary,labels)])
    ax.invert_yaxis()
    ax.set(xlim=(-.03,1.15),xlabel='Pass fraction with 95% Wilson interval',
           title='G1 simulation | Outage and solver-stop passes require a guarded abort')
    ax.grid(axis='x',alpha=.25)
    fig.savefig(output/'matrix.png',dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    seeds = cfg['seeds'][:1] if args.smoke else cfg['seeds']
    jobs = [(name,mode,seed,cfg) for name,mode in cases(cfg) for seed in seeds]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate,jobs))
    # Avoid scheduling deadline-sensitive cancellation alongside CPU workers.
    rows.extend(evaluate(('cancel','cpp',seed,cfg)) for seed in seeds)
    output = Path('artifacts/m14/smoke' if args.smoke else 'artifacts/m14')
    summary = summarize(rows)
    paths = [CONFIG,ROOT/'configs/estimator.yaml',ROOT/'uv.lock']
    report = dict(command='uv run python benchmarks/release.py'+(' --smoke' if args.smoke else ''),
                  sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in paths},
                  platform=platform.platform(),cpu_count=os.cpu_count(),python=sys.version.split()[0],
                  packages={k:importlib.metadata.version(k) for k in ('mujoco','numpy','scipy','osqp')},
                  assets=REVISION,seeds=seeds,summary=summary)
    write_json(output/'trials.json',dict(trials=rows))
    write_json(output/'summary.json',report)
    plot(summary,output)
    for r in summary:
        print(r['case'],r['mode'],r['passed'],r['n'],r['stops'])
    if args.smoke:
        # Guard the repeatable seed-42 cases, not stress ablations or wall-clock jitter.
        required = {'stand','reach_0','reach_1','reach_2','push_5_0','payload',*EXPECTED}
        for row in rows:
            if row['case'] in required and row['mode']=='eskf' and not row['passed']:
                raise SystemExit(f"Release regression: {row}")


if __name__ == '__main__':
    main()
