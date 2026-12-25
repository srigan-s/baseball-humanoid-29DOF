import numpy as np
import pytest

pytest.importorskip('gymnasium')

from humanoid_wbc.simulation.batting import AimPitch, Pitch
from humanoid_wbc.tasks.batting_aim import (
    AimEnv, centered, choices, outcome, paired, replay, selected, simulate, summary,
)
from humanoid_wbc.tasks.batting_rl import BOUNDS, BattingEnv, correction
from humanoid_wbc.tasks.curriculum import scenario


def test_residual_interface_is_seeded_bounded_and_single_decision():
    env = BattingEnv()
    first, meta = env.reset(seed=211)
    obs, again = env.reset(seed=211)
    assert env.observation_space.contains(obs) and again == meta
    np.testing.assert_array_equal(first, obs)
    np.testing.assert_allclose(correction(np.full(5, -2.)), -BOUNDS)
    with pytest.raises(ValueError):
        correction([0., 0., np.nan, 0., 0.])
    _, score, done, truncated, _ = env.step(np.zeros(5))
    assert np.isfinite(score) and done and not truncated
    with pytest.raises(RuntimeError):
        env.step(np.zeros(5))


def test_aim_choice_replays_identical_forecast_and_preserves_support_guard():
    row = simulate(('final', 1001))
    assert [r['aim'] for r in row['options']] == list(AimPitch.targets)
    assert row['options'][0]['failure'] == 'Double-support corner contact assumption lost'
    assert row['options'][1]['success']
    env = AimEnv([row])
    obs, _ = env.reset(seed=1)
    np.testing.assert_array_equal(obs, row['observation'])
    assert env.step(0)[1:] == (-1., True, False, {})
    with pytest.raises(RuntimeError):
        env.step(1)
    env.reset()
    assert env.step(1)[1] == pytest.approx(1.-abs(row['options'][1]['y'])/.25)

    seed, pitch = scenario(8, 'final', 1001)
    scene = AimPitch(pitch, seed, lambda obs: 1)
    for _ in range(2):
        assert scene.aim_action is scene.aim_observation is None
        assert outcome(scene) == row['options'][1]
        np.testing.assert_array_equal(scene.aim_observation, obs)
        assert scene.controller.balance.records
        scene.reset()


def test_aim_only_runs_on_feasible_plans_and_rejects_invalid_actions():
    scene = AimPitch(Pitch(lateral=.3), 42, lambda obs: pytest.fail('Declined swing'))
    declined = outcome(scene)
    assert declined['failure'] == 'No swing' and not declined['success']
    assert scene.aim_observation is None
    scene = AimPitch(Pitch(), 42, lambda obs: -1)
    with pytest.raises(ValueError, match='aim index'):
        outcome(scene)


def test_aim_scoring_keeps_declines_and_requires_controlled_return():
    hit = dict(success=True, hit=True, fair=True, passed=True, unsafe=False, rejected=False,
               failure=None, y=.05)
    miss = dict(hit, success=False, passed=False, failure='Grasp lost', y=0.)
    decline = dict(miss, hit=False, fair=False, failure='No swing', y=None)
    rows = [dict(observation=[.5, 0., 1.], options=[miss, miss, hit]),
            dict(observation=None, options=[decline]*3)]
    choices(rows, {})
    assert selected(rows[0], 'edge') == miss
    assert centered(selected(rows[0], 'nearest')) and not centered(miss)
    score = summary(rows, 'nearest')
    assert score['n'] == 2 and score['centered'] == score['success'] == 1
    assert score['actions'] == [0, 0, 1] and score['failures'] == {'No swing': 1}
    comparison = paired(rows, 'nearest', 'center')['centered']
    assert comparison['wins'] == 1 and comparison['losses'] == 0 and comparison['delta'] == .5


def test_live_aim_replay_uses_the_same_pitch_and_policy_as_batched_scoring():
    sb3 = pytest.importorskip('stable_baselines3')
    row = simulate(('final', 2000))
    model = sb3.PPO('MlpPolicy', AimEnv([row]), device='cpu', seed=210)
    choices([row], {'policy': model})
    scene = replay(0, model)
    assert scene.seed == row['seed']
    assert outcome(scene) == selected(row, 'policy')
    assert scene.aim_action == row['actions']['policy']
    assert outcome(replay(0)) == selected(row, 'center')
