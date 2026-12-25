import numpy as np
import pytest

from humanoid_wbc.control.learned import LearnedCorrection


def test_frozen_prediction_bounds_and_fallback():
    model = LearnedCorrection()
    model.b2[:] = [30,40]
    assert np.linalg.norm(model.predict(model.mean)) == pytest.approx(.3)
    assert model.predict(model.mean+7*model.scale) is None
    model.b2[0] = np.nan
    assert model.predict(model.mean) is None
    model.update(0.,[0,0],None)
    np.testing.assert_array_equal(model.update(.01,[0,0],[0,0]),[0,0])
    assert model.fallbacks == 1
    with pytest.raises(RuntimeError,match='Stale'):
        model.update(.1,[0,0],[0,0])


def test_unseen_velocity_returns_to_nominal_without_stale_correction():
    model = LearnedCorrection()
    model.update(0.,[0,0],None)
    model.update(.01,[.001,0],[0,0])
    assert np.linalg.norm(model.estimate) > 0
    np.testing.assert_array_equal(model.update(.02,[2.,0],[0,0]),[0,0])
    assert model.fallbacks == 1
