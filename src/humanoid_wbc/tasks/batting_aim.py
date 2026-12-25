"""Paired, one-decision PPO experiment for lateral aim on slow lobs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np

from ..simulation.batting import AimPitch, Pitched
from ..telemetry.files import write_json
from .batting import evaluate
from .batting_benchmark import interval
from .curriculum import scenario


SEEDS = (210, 211, 212)
CENTER_TOLERANCE = .05
FIXED = {'minus': 0, 'center': 1, 'plus': 2}
FINAL_START = 2000


def outcome(scene):
    result = evaluate(scene, 2.9)
    active = bool(scene.plan and scene.hit and 'SWING' in scene.phases)
    unsafe = any(result[k] for k in ('fell', 'joint_violation', 'torque_violation', 'self_contact'))
    success = active and result['passed'] and result['fair'] and not unsafe
    landing = result['landing_xy']
    return dict(hit=active, fair=result['fair'], passed=result['passed'], success=success,
                failure=result['failure'], unsafe=unsafe, rejected=scene.residual_rejected,
                y=landing[1] if landing is not None and active else None,
                aim=scene.plan.lateral if scene.plan else None)


def simulate(key):
    split, index = key
    seed, pitch = scenario(8, split, index)
    options = []
    for action in range(len(AimPitch.targets)):
        scene = AimPitch(pitch, seed, lambda obs, index=action: index)
        options.append(outcome(scene))
        if action == 0:
            observation = scene.aim_observation
            if observation is None:
                # No action was possible; keep the pitch in all evaluation denominators.
                options *= len(AimPitch.targets)
                break
        elif not np.array_equal(observation, scene.aim_observation):
            raise RuntimeError(f'Aim affected the pre-commit state on pitch {seed}')
    row = dict(seed=seed, speed=pitch.speed, options=options,
               observation=None if observation is None else observation.tolist())
    if split == 'final':
        row['original'] = outcome(Pitched(pitch, seed, 'mpc'))
        row['compact'] = outcome(AimPitch(pitch, seed))
    return row


def bank(split, count, workers):
    start = 5000 if split == 'train' else FINAL_START
    keys = [(split, start+i) for i in range(count)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for n, row in enumerate(pool.map(simulate, keys), 1):
            rows.append(row)
            if n % 32 == 0 or n == count:
                print(f'{split}: {n}/{count} pitches', flush=True)
    return rows


def reward(result):
    if not result['success']:
        return -1.
    return 1. - abs(result['y'])/.25


class AimEnv(gym.Env):
    """Exact replay of a finite training bank: only the chosen action pays a reward."""

    def __init__(self, rows):
        self.rows = [row for row in rows if row['observation'] is not None]
        if not self.rows:
            raise ValueError('No feasible training pitches')
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(AimPitch.targets))
        self.current = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current = self.rows[self.np_random.integers(len(self.rows))]
        return np.array(self.current['observation'], dtype=np.float32), {}

    def step(self, action):
        if self.current is None:
            raise RuntimeError('Reset before selecting aim')
        if not self.action_space.contains(action):
            raise ValueError('Invalid aim action')
        score = reward(self.current['options'][action])
        self.current = None
        return np.zeros(3, dtype=np.float32), score, True, False, {}


def train(rows, output, steps):
    from stable_baselines3 import PPO
    import torch

    torch.set_num_threads(1)
    models = {}
    for seed in SEEDS:
        model = PPO('MlpPolicy', AimEnv(rows), device='cpu', seed=seed, n_steps=256,
                    batch_size=64, n_epochs=4, gamma=1., learning_rate=.001,
                    policy_kwargs=dict(net_arch=[16, 16]))
        model.learn(total_timesteps=steps)
        model.save(output/f'aim-{seed}.zip')
        models[f'ppo_{seed}'] = model
    return models


def replay(trial, model=None):
    """Run a held-out pitch live, choosing center or querying the actor at commit."""
    if not 0 <= trial < 10000-FINAL_START:
        raise ValueError('Aim replay requires --trial 0..7999')
    if model is not None and (model.observation_space.shape != (3,)
                              or getattr(model.action_space, 'n', None) != len(AimPitch.targets)):
        raise ValueError('Expected a discrete batting_aim checkpoint')
    seed, pitch = scenario(8, 'final', FINAL_START+trial)

    def selector(obs):
        if model is None:
            return FIXED['center']
        return model.predict(obs, deterministic=True)[0].item()

    return AimPitch(pitch, seed, selector)


def choices(rows, models):
    valid = [row for row in rows if row['observation'] is not None]
    if not valid:
        return
    observations = np.array([row['observation'] for row in valid], dtype=np.float32)
    predictions = {name: model.predict(observations, deterministic=True)[0]
                   for name, model in models.items()}
    for i, row in enumerate(valid):
        mean, _, sigma = np.multiply(row['observation'], AimPitch.observation_scale)
        edge = np.sign(mean)*max(0., abs(mean)-sigma)
        row['actions'] = dict(nearest=int(np.argmin(abs(np.array(AimPitch.targets)-mean))),
                              edge=int(np.argmin(abs(np.array(AimPitch.targets)-edge))))
        row['actions'].update({name: int(values[i]) for name, values in predictions.items()})


def selected(row, name):
    if name in ('original', 'compact'):
        return row[name]
    if row['observation'] is None:
        return row['options'][0]
    index = FIXED[name] if name in FIXED else row['actions'][name]
    return row['options'][index]


def centered(result):
    return result['success'] and abs(result['y']) <= CENTER_TOLERANCE


def summary(rows, name):
    scores = [selected(row, name) for row in rows]
    errors = [abs(r['y']) for r in scores if r['success']]
    counts = {key: sum(r[key] for r in scores)
              for key in ('hit', 'fair', 'passed', 'success', 'unsafe', 'rejected')}
    counts['centered'] = sum(centered(r) for r in scores)
    actions = None
    if name not in ('original', 'compact'):
        chosen = Counter(FIXED[name] if name in FIXED else r['actions'][name]
                         for r in rows if r['observation'] is not None)
        actions = [chosen[i] for i in range(len(AimPitch.targets))]
    failures = Counter(r['failure'] or ('Safety flag' if r['unsafe'] else 'Outside target')
                       for r in scores if not r['success'])
    return dict(n=len(rows), **counts, failures=dict(failures), actions=actions,
                median_error_mm=float(np.median(errors)*1000) if errors else None,
                ci95={k: interval(counts[k], len(rows)) for k in ('success', 'centered')})


def paired(rows, policy, baseline):
    """Resample whole pitches, not individual outcomes or the three training seeds."""
    pairs = [(selected(r, policy), selected(r, baseline)) for r in rows]
    result = {}
    for key, metric in [('success', lambda r: r['success']), ('centered', centered)]:
        differences = [int(metric(a))-int(metric(b)) for a, b in pairs]
        wins, losses = differences.count(1), differences.count(-1)
        n = len(rows)
        # A bootstrap draw has just three possible paired differences: +1, -1 or 0.
        rng = np.random.default_rng(24)
        draws = rng.multinomial(n, [wins/n, losses/n, (n-wins-losses)/n], size=10000)
        ci = np.quantile((draws[:, 0]-draws[:, 1])/n, [.025, .975])
        result[key] = dict(wins=wins, losses=losses, delta=(wins-losses)/n, ci95=ci.tolist())
    return result


def report(training, test, models, steps):
    rules = (*FIXED, 'nearest', 'edge')
    return dict(steps=steps, train={k: summary(training, k) for k in (*rules, *models)},
                final={k: summary(test, k) for k in ('original', 'compact', *rules, *models)},
                paired={k: {b: paired(test, k, b) for b in (*rules, 'compact')} for k in models})


def run(output, workers, train_count, test_count, steps):
    training = bank('train', train_count, workers)
    write_json(output/'train.json', dict(trials=training))
    models = train(training, output, steps)
    choices(training, models)
    test = bank('final', test_count, workers)
    choices(test, models)
    results = report(training, test, models, steps)
    write_json(output/'trials.json', dict(trials=test))
    write_json(output/'summary.json', results)
    for name, score in results['final'].items():
        print(name, score)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('artifacts/aim'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--train-count', type=int, default=1024)
    parser.add_argument('--test-count', type=int, default=512)
    parser.add_argument('--steps', type=int, default=32768)
    args = parser.parse_args()
    if not 1 <= args.train_count <= 5000 or not 1 <= args.test_count <= 8000:
        parser.error('Expected 1..5000 training and 1..8000 evaluation pitches')
    if args.workers < 1 or args.steps < 256 or args.steps % 256:
        parser.error('Use positive workers and a positive multiple of 256 steps')
    run(args.output, args.workers, args.train_count, args.test_count, args.steps)
