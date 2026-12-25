import numpy as np
import pytest
from humanoid_wbc.simulation.live import LiveExperiment


@pytest.mark.parametrize("trial", [0, 1, 2])
def test_live_reach_uses_same_targets_and_physics(trial):
    experiment = LiveExperiment("fixed-base-reach", trial)
    for _ in range(1500):
        experiment.step()
    error = np.linalg.norm(experiment.data.site_xpos[experiment.model.site("left_hand").id] - experiment.target)
    assert error < experiment.cfg["tracking_tolerance_m"]
    assert not any(w.number for w in experiment.data.warning)
    experiment.reset()
    assert experiment.data.time == 0
    assert experiment.step_count == 0


def test_live_pd_baseline_and_gravity_compensation():
    errors = []
    for compensation in (False, True):
        experiment = LiveExperiment("joint-pd", gravity_compensation=compensation)
        for _ in range(2000):
            experiment.step()
        aid = experiment.model.actuator(experiment.cfg["joint"]).id
        errors.append(abs(experiment.data.qpos[experiment.qids[aid]] - experiment.initial[aid] - experiment.offset[aid]))
        assert np.all(np.abs(experiment.data.ctrl) <= experiment.model.actuator_ctrlrange[:, 1])
        assert not any(w.number for w in experiment.data.warning)
    assert errors[1] < errors[0]
    assert errors[1] < .015
