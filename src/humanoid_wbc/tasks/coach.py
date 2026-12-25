"""Offline structured experiments. This module never runs in the motor loop."""
import argparse
from collections import Counter
import json
import sys
from pathlib import Path

from ..telemetry.files import write_json
from .curriculum import scenario


class MissingCurriculum(FileNotFoundError):
    pass


def read_metrics(run):
    path = run/'learning.json'
    if not path.is_file():
        raise MissingCurriculum(f'Missing curriculum results: {path}')
    metrics = json.loads(path.read_text())
    if not metrics.get('stages'):
        raise MissingCurriculum(f'No completed curriculum stages in {path}')
    return metrics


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


def agent_plan(metrics, proposal):
    """Validate an offline agent's JSON proposal before any model is loaded."""
    baseline = select(metrics, 'fixed')
    if set(proposal) != {'candidate', 'training_level', 'cpu_steps'}:
        raise ValueError('Expected only candidate, training_level and cpu_steps')
    if (any(type(v) is not int for v in proposal.values())
            or not 2 <= proposal['candidate'] <= baseline['level']
            or not 2 <= proposal['training_level'] <= baseline['level']
            or proposal['cpu_steps'] not in (0, 4, 8)):
        raise ValueError('Proposal outside approved checkpoint, level or CPU budget')
    return dict(baseline, strategy='agent', **proposal)


def benchmark(run, checkpoint, level, count, *, training_level=None, cpu_steps=0):
    from stable_baselines3 import PPO
    from .batting_rl import policy_trial
    if not 1 <= count <= 8 or not 2 <= level <= 8 or not 2 <= checkpoint <= level:
        raise ValueError('Only small validation banks and existing stage checkpoints are supported')
    model = PPO.load(run/f'level-{checkpoint}.zip', device='cpu')
    if cpu_steps:
        from .batting_rl import BattingEnv
        if cpu_steps not in (4, 8) or training_level not in range(2, level+1):
            raise ValueError('Unapproved CPU experiment')
        env = BattingEnv(training_level)
        model.set_env(env)
        model.set_random_seed(230)
        model.learn(total_timesteps=cpu_steps)
        model.save(run/'coach-candidate.zip')
        write_json(run/'coach-training.json', dict(seed=230, episodes=env.history))
    trials = []
    for i in range(count):
        print(f'Checkpoint {checkpoint}: evaluating {i+1}/{count}...', file=sys.stderr, flush=True)
        key, pitch = scenario(level, 'validation', 1000+10*level+i)
        trials.append(policy_trial(model, pitch, key))
    return trials


def compare(reference, candidate):
    if not reference or [r['seed'] for r in reference] != [r['seed'] for r in candidate]:
        raise ValueError('Checkpoint comparisons require paired seeds')
    delta = sum(r['passed'] for r in candidate)-sum(r['passed'] for r in reference)
    return dict(delta_passes=delta, improved=delta > 0, failures_before=failures(reference),
                failures_after=failures(candidate))


def experiment(run, strategy, count, proposal=None):
    metrics = read_metrics(run)
    plan = select(metrics, strategy) if proposal is None else agent_plan(metrics, proposal)
    for level in {plan['reference'], plan['candidate']}:
        path = run/f'level-{level}.zip'
        if not path.is_file():
            raise MissingCurriculum(f'Missing curriculum checkpoint: {path}')
    before = benchmark(run, plan['reference'], plan['level'], count)
    steps = plan.get('cpu_steps', 0)
    after = (before if plan['candidate'] == plan['reference'] and not steps else
             benchmark(run, plan['candidate'], plan['level'], count,
                       training_level=plan.get('training_level'), cpu_steps=steps))
    report = dict(plan=plan, comparison=compare(before, after), reference=before, candidate=after)
    write_json(run/f"coach-{plan['strategy']}.json", report)
    return report['comparison']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path('artifacts/m22'))
    parser.add_argument('--strategy', choices=['fixed', 'diagnostic'], default='diagnostic')
    parser.add_argument('--count', type=int, default=2)
    parser.add_argument('--proposal', type=Path, help='Bounded JSON from an offline coach')
    args = parser.parse_args()
    proposal = json.loads(args.proposal.read_text()) if args.proposal else None
    try:
        print(json.dumps(experiment(args.run, args.strategy, args.count, proposal), indent=2))
    except MissingCurriculum as exc:
        parser.error(f'{exc}. Pass --run with a completed curriculum or run:\n'
                     'uv run --extra batting python -m humanoid_wbc.tasks.batting_rl '
                     '--curriculum --steps 4 --output artifacts/m22')
    except KeyboardInterrupt:
        parser.exit(130, '\nCoach interrupted.\n')
