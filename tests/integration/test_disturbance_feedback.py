import numpy as np

from humanoid_wbc.tasks.disturbance import PerturbedPlant, trial


def test_seeded_push_pair():
    fixed, aided = [trial('push',42,mode) for mode in (False,True)]
    assert fixed['parameters'] == aided['parameters']
    assert fixed['recovered'] and aided['recovered']
    assert aided['push_rmse_m_s2'] < fixed['push_rmse_m_s2']
    assert aided['com_rmse_m'] < fixed['com_rmse_m']


def test_delay_is_plant_only_and_reset_clears_history():
    e = PerturbedPlant('delay',42,True)
    for _ in range(5):
        e.step()
    initial = e.data.ctrl.copy()
    for _ in range(e.delay_ticks):
        e.step()
        np.testing.assert_array_equal(e.data.ctrl,initial)
    issued = e.held_command.copy()
    assert np.linalg.norm(issued-initial) > 0
    e.step()
    np.testing.assert_array_equal(e.data.ctrl,issued)
    e.reset()
    assert e.feedback.core.observer.time is None
    assert not np.any(e.queue)


def test_payload_does_not_change_controller_model():
    e = PerturbedPlant('payload',42,True)
    expected = e.feedback.model.body_mass.sum()+e.parameters['payload_kg']
    np.testing.assert_allclose(e.model.body_mass.sum(),expected)
