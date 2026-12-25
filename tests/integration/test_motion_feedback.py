import mujoco
import pytest

from humanoid_wbc.tasks.motion import run_motion


def test_motion_viewer_replay_clears_targets_and_preserves_viewer_handles():
    from humanoid_wbc.simulation.motion_viewer import MotionExperiment, draw_motion, overlay

    e = MotionExperiment('both')
    model, data = e.model, e.data
    scene = mujoco.MjvScene(model, maxgeom=100)
    for _ in range(300):
        e.step()
    draw_motion(scene,e)
    text = overlay(e,False,False)
    assert 'Left tracking' in text and 'Right tracking' in text
    assert scene.ngeom > 2
    e.scenario = 'stand'
    e.reset()
    draw_motion(scene,e)
    assert e.model is model and e.data is data
    assert scene.ngeom == 2 and not e.targets
    assert 'PAUSED' in overlay(e,True,False)


@pytest.mark.parametrize('scenario',['moving','both','cancel'])
def test_estimated_motion(scenario):
    result = run_motion(scenario)
    assert result['failure'] is None
    assert result['simulated_s'] == pytest.approx(5.)
    assert not result['observed_fall'] and not result['saturated_ticks']
    assert result['min_modeled_clearance_m'] > 0
    assert result['max_slip_m'] < .02
    if scenario == 'cancel':
        assert result['status'] == 'cancelled' and not result['completed']
    else:
        assert result['completed']
    if scenario == 'both':
        assert set(result['final']) == {'left','right'}
        assert result['peak_relative_error_m_rad'][0] < .01
