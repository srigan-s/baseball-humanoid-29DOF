import numpy as np
import pytest

from humanoid_wbc.simulation.estimated import EstimatedExperiment
from humanoid_wbc.tasks.disturbance import trial


def test_failed_solve_clears_an_existing_command():
    e = EstimatedExperiment()
    for _ in range(10):
        e.step()
    assert np.linalg.norm(e.data.ctrl) > 0
    e.feedback.core.max_iterations = 1
    with pytest.raises(RuntimeError,match='Standing QP: maximum iterations reached'):
        e.step()
    assert not e.data.ctrl.any()


def test_learned_push_stays_inside_release_envelope():
    result = trial('push',300,False,learned=True)
    assert result['completed'] and result['recovered']
    assert result['com_rmse_m'] < .003
    assert result['max_slip_m'] < .002
    assert result['fallbacks'] > 0
