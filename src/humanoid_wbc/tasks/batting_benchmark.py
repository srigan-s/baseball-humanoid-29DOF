"""Paired final evaluation. No training, tuning or checkpoint selection here."""
import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

from ..control.cpp_backend import CppBackend
from ..simulation.batting import Pitch, Pitched
from ..telemetry.files import write_json
from .batting import evaluate
from .curriculum import scenario


def interval(successes, n):
    """Wilson 95% interval for a binomial proportion."""
    p, z = successes/n, 1.96
    center = p+z*z/(2*n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [float(max(0., (center-radius)/(1+z*z/n))), float(min(1., (center+radius)/(1+z*z/n)))]


def summarize(rows, latency):
    n = len(rows)
    summary = dict(n=n, controller_us_p50_p95_p99=np.percentile(latency, [50, 95, 99]).tolist(),
                   missed_deadlines=sum(r['missed_deadlines'] for r in rows), ticks=len(latency))
    for key in ('contacted', 'fair', 'passed', 'fell', 'joint_violation', 'torque_violation'):
        count = sum(r[key] for r in rows)
        summary[key] = dict(count=count, rate=count/n, ci95=interval(count, n))
    for key in ('speed_m_s', 'forward_m_s', 'abs_timing_s', 'bat_rmse_m', 'ball_rmse_m',
                'peak_grip_m', 'peak_grip_rad', 'peak_slip_m', 'recovery_s'):
        values = [r[key] for r in rows if r[key] is not None]
        mean = float(np.mean(values)) if values else None
        ci = None
        if len(values) > 1:
            half = t.ppf(.975, len(values)-1)*np.std(values, ddof=1)/np.sqrt(len(values))
            ci = [float(mean-half), float(mean+half)]
        summary[key] = dict(n=len(values), mean=mean, ci95=ci)
    return summary


def benchmark(output, checkpoint, count, native=False, validation=False, start_index=0):
    from stable_baselines3 import PPO
    from .batting_rl import observe, apply_policy
    if start_index < 0 or count < 1 or start_index+count > 10000:
        raise ValueError('Final scenario indices must be within 0..9999')
    if validation and start_index:
        raise ValueError('Validation uses a fixed bank, not a final start index')
    policy = PPO.load(checkpoint, device='cpu')
    backend = CppBackend() if native else None
    modes = ('mpc', 'learned') if validation else ('fixed', 'predictive', 'mpc', 'learned')
    rows, timing = [], {mode: [] for mode in modes}
    bank = ([(11000+i, Pitch(speed)) for i, speed in enumerate((1.19, 1.27, 1.33))]
            if validation else [scenario(8, 'final', i) for i in range(start_index, start_index+count)])
    for index, (seed, pitch) in enumerate(bank, 1):
        for mode in modes:
            print(f'Pitch {index}/{len(bank)}: {mode} (seed {seed})', file=sys.stderr, flush=True)
            scene = Pitched(pitch, seed, mode)
            scene.controller.native_task = backend
            if mode == 'learned':
                apply_policy(policy, scene)
            else:
                observe(scene, seed)
            result = evaluate(scene, 2.76, output/str(seed)/mode)
            timing[mode].extend(scene.latency_us)
            active = bool(scene.hit and scene.plan and 'SWING' in scene.phases)
            rows.append(dict(mode=mode, seed=seed, pitch=asdict(pitch), contacted=active,
                             speed_m_s=float(np.linalg.norm(scene.exit)) if active and scene.exit is not None else None,
                             forward_m_s=float(scene.exit[0]) if active and scene.exit is not None else None,
                             abs_timing_s=abs(result['timing_error_s']) if active else None,
                             residual=scene.residual.tolist(), rejected=scene.residual_rejected, **result))
    summary = {mode: summarize([r for r in rows if r['mode'] == mode], timing[mode]) for mode in modes}
    write_json(output/'trials.json', dict(checkpoint=checkpoint.name, native=native,
                                         validation=validation, trials=rows))
    write_json(output/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/m21/policy.zip'))
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--start-index', type=int, default=0, help='First final-bank index (seed minus 40000)')
    parser.add_argument('--native', action='store_true')
    args = parser.parse_args()
    if not args.checkpoint.suffix:
        args.checkpoint = args.checkpoint.with_suffix('.zip')
    if not args.checkpoint.is_file():
        parser.error(f'Missing checkpoint: {args.checkpoint}. Pass --checkpoint with a saved policy '
                     'or finish training first:\nuv run --extra batting python -m '
                     'humanoid_wbc.tasks.batting_rl --seed 210 --steps 8')
    output = args.output or Path('artifacts/m21/validation' if args.validation else 'artifacts/m24')
    try:
        print(json.dumps(benchmark(output, args.checkpoint, args.count, args.native, args.validation,
                                   args.start_index), indent=2))
    except KeyboardInterrupt:
        parser.exit(130, '\nBenchmark interrupted.\n')
