"""Optional CPU PPO. One pre-commit residual decision per physical episode."""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from ..estimation.fusion import SensorFusion
from ..estimation.sensors import SyntheticSensors
from ..estimation.so3 import quaternion
from ..kinematics.jacobian import site_jacobian
from ..simulation.batting import Batting, Pitched, Pitch, PLATE
from ..simulation.estimated import estimator_config
from ..telemetry.files import write_json
from .batting import evaluate
from .curriculum import scenario, promoted


BOUNDS = np.array([.008, .004, .003, .015, .02])


def observe(scene, seed):
    """Collect a causal 140 ms sensor prefix, then reconstruct barrel FK."""
    cfg = estimator_config()
    sensors = SyntheticSensors(scene.model, cfg['sensors'], seed)
    fusion = SensorFusion(cfg)
    for _ in range(140):
        d = scene.data
        fusion.receive(sensors.sample(scene.model, d), d.time)
        scene.step()
    state, _, q, v, feet, omega = fusion.snapshot(scene.data.time)
    m = scene.robot.model
    d = mujoco.MjData(m)
    d.qpos[:7] = np.r_[state.p, state.q]
    d.qvel[:6] = np.r_[state.v, omega]
    d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]] = q
    d.qvel[m.jnt_dofadr[m.actuator_trnid[:, 0]]] = v
    mujoco.mj_forward(m, d)
    bat = d.site('bat_target')
    k = scene.filter
    hit = k.intercept(PLATE[0], 1.1)
    return np.r_[q, v, state.q, state.v, feet, k.state, np.sqrt(k.P.diagonal()),
                 bat.xpos, quaternion(bat.xmat.reshape(3, 3)), site_jacobian(m, d, 'bat_target')@d.qvel,
                 hit.time-scene.data.time if hit else -1., float(scene.phase != 'READY')].astype(np.float32)


def correction(action):
    action = np.asarray(action, dtype=float)
    if action.shape != (5,) or not np.isfinite(action).all():
        raise ValueError('Expected five finite corrections')
    return np.clip(action, -1, 1)*BOUNDS


def reward(result, action):
    exit_v = result['exit_m_s'] or [0., 0., 0.]
    contact = result['contact'] is not None and 'SWING' in result['phases']
    unsafe = sum(result[k] for k in ('fell', 'joint_violation', 'torque_violation', 'self_contact'))
    return float(2*contact + result['fair'] + exit_v[0] - abs(exit_v[1]) + result['recovered']
                 - 10*abs(result['timing_error_s'] or 0.) - 3*unsafe - 50*result['peak_slip_m']
                 - 100*result['peak_grip_m'] - (result['effort'] or 0.) - (result['slew'] or 0.)
                 - .02*np.mean(np.square(action)) - ('SWING' in result['phases'] and not contact)
                 - 2*(not result['passed']))


class BattingEnv(gym.Env):
    def __init__(self, level=None):
        self.level = level
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (94,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (5,), dtype=np.float32)
        self.history = []
        self.scene = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        key = int(self.np_random.integers(0, 10000))
        pitch = (scenario(self.level, 'train', key)[1] if self.level is not None else
                 Pitch(speed=self.np_random.uniform(1.18, 1.32)))
        self.scene = Pitched(pitch, key, 'learned')
        obs = observe(self.scene, key)
        return obs, {'pitch_seed': key}

    def step(self, action):
        if self.scene is None:
            raise RuntimeError('Reset before taking a residual action')
        scene = self.scene
        scene.residual = correction(action)
        result = evaluate(scene, 2.76)
        score = reward(result, scene.residual/BOUNDS)
        self.history.append(dict(seed=scene.seed, speed=scene.pitch.speed, reward=score,
                                 passed=result['passed'], failure=result['failure']))
        self.scene = None
        return np.zeros(94, dtype=np.float32), score, True, False, {'passed': result['passed']}


def apply_policy(model, scene):
    obs = observe(scene, scene.seed)
    scene.residual = correction(model.predict(obs, deterministic=True)[0])


def policy_trial(model, pitch, seed, output=None):
    scene = Pitched(pitch, seed, 'learned')
    apply_policy(model, scene)
    result = evaluate(scene, 2.76, output)
    result.update(seed=seed, correction=scene.residual.tolist(), rejected=scene.residual_rejected)
    return result


def train(output, seed, steps, curriculum=False):
    print(f'Loading CPU PPO. Output: {output}', file=sys.stderr, flush=True)
    from stable_baselines3 import PPO
    if steps < 4 or steps % 4:
        raise ValueError('Use a positive multiple of four episodes')
    env = BattingEnv(2 if curriculum else None)
    config = dict(seed=seed, n_steps=4, batch_size=4, n_epochs=3, device='cpu', gamma=1.)
    model = PPO('MlpPolicy', env, **config)
    output.mkdir(parents=True, exist_ok=True)
    stages = []
    if curriculum:
        print('Level 1: checking stationary tee contact...', file=sys.stderr, flush=True)
        tee = evaluate(Batting(), 3.3)
        write_json(output/'tee.json', tee)
        if not tee['passed']:
            raise RuntimeError('Stationary prerequisite failed')
    for level in (range(2, 9) if curriculum else [None]):
        env.level = level
        if stages:
            # SB3 auto-resets after the last episode, still at the previous level.
            model.set_env(model.get_env(), force_reset=True)
        label = f'Level {level}' if curriculum else 'PPO'
        first = len(env.history)
        print(f'{label}: training {steps} episodes...', file=sys.stderr, flush=True)

        def progress(_locals, _globals):
            row = env.history[-1]
            print(f"{label}: episode {len(env.history)-first}/{steps}, reward {row['reward']:.3f}, "
                  f"{row['failure'] or 'passed'}", file=sys.stderr, flush=True)
            return True

        model.learn(total_timesteps=steps, reset_num_timesteps=not stages, callback=progress)
        model.save(output/'policy.zip')
        print(f"Saved {output/'policy.zip'}", file=sys.stderr, flush=True)
        if curriculum:
            model.save(output/f'level-{level}.zip')
            rows = []
            for i in range(4):
                print(f'{label}: validating {i+1}/4...', file=sys.stderr, flush=True)
                key, pitch = scenario(level, 'validation', 10*level+i)
                rows.append(policy_trial(model, pitch, key))
            stages.append(dict(level=level, promoted=promoted(rows), trials=rows))
        write_json(output/'learning.json', dict(config=config, steps=steps, bounds=BOUNDS.tolist(),
                                               episodes=env.history, stages=stages))
        if curriculum and not stages[-1]['promoted']:
            print(f'{label}: promotion threshold not met; stopping.', file=sys.stderr)
            break
    print(f"Finished. Saved {output/'learning.json'}", file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=210)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--curriculum', action='store_true')
    args = parser.parse_args()
    output = args.output or Path('artifacts/m22' if args.curriculum else 'artifacts/m21')
    try:
        train(output, args.seed, args.steps, args.curriculum)
    except KeyboardInterrupt:
        parser.exit(130, '\nTraining interrupted. Rerun and wait for "Finished" before evaluation.\n')
