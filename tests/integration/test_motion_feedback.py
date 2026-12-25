import pytest

from humanoid_wbc.tasks.motion import run_motion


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
