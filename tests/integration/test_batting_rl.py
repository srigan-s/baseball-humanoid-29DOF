import numpy as np
import pytest

pytest.importorskip('gymnasium')

from humanoid_wbc.tasks.batting_rl import BOUNDS, BattingEnv, correction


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
