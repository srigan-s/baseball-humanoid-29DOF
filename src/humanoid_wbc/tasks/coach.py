"""Offline structured experiments. This module never runs in the motor loop."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ..telemetry.files import write_json
from .curriculum import scenario


def read_metrics(run):
    return json.loads((run/'learning.json').read_text())


def failures(rows):
    return dict(Counter(row['failure'] for row in rows if not row['passed']))


def select(metrics, strategy='diagnostic'):
    """Return only approved CPU pilot settings, not source or controller overrides."""
    if strategy not in ('diagnostic', 'fixed'):
        raise ValueError('Unknown selection strategy')
    last = metrics['stages'][-1]
    level = last['level']
    counts = failures(last['trials'])
    dominant = max(counts, key=counts.get) if counts else None
    retry = strategy == 'diagnostic' and not last['promoted']
    return dict(level=level, reference=level, candidate=level-1 if retry and level > 2 else level,
                dominant=dominant, next_cpu_steps=8 if retry else 4, strategy=strategy)


def benchmark(run, checkpoint, level, count):
    from stable_baselines3 import PPO
    from .batting_rl import policy_trial
    if not 1 <= count <= 8 or not 2 <= level <= 8 or not 2 <= checkpoint <= level:
        raise ValueError('Only small validation banks and existing stage checkpoints are supported')
    model = PPO.load(run/f'level-{checkpoint}.zip', device='cpu')
    trials = []
    for i in range(count):
        key, pitch = scenario(level, 'validation', 1000+10*level+i)
        trials.append(policy_trial(model, pitch, key))
    return trials


def compare(reference, candidate):
    if not reference or [r['seed'] for r in reference] != [r['seed'] for r in candidate]:
        raise ValueError('Checkpoint comparisons require paired seeds')
    delta = sum(r['passed'] for r in candidate)-sum(r['passed'] for r in reference)
    return dict(delta_passes=delta, improved=delta > 0, failures_before=failures(reference),
                failures_after=failures(candidate))


def experiment(run, strategy, count):
    plan = select(read_metrics(run), strategy)
    before = benchmark(run, plan['reference'], plan['level'], count)
    after = (before if plan['candidate'] == plan['reference'] else
             benchmark(run, plan['candidate'], plan['level'], count))
    report = dict(plan=plan, comparison=compare(before, after), reference=before, candidate=after)
    write_json(run/f'coach-{strategy}.json', report)
    return report['comparison']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path('artifacts/m22'))
    parser.add_argument('--strategy', choices=['fixed', 'diagnostic'], default='diagnostic')
    parser.add_argument('--count', type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(experiment(args.run, args.strategy, args.count), indent=2))
