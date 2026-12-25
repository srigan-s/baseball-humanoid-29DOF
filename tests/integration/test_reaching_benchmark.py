import numpy as np
import pytest
from humanoid_wbc.simulation.reaching import ReachingExperiment
from humanoid_wbc.tasks.push_recovery import ObservedController,trial

@pytest.mark.parametrize('index',[0,1,2])
def test_coordinated_reach(index):
    e=ReachingExperiment(index)
    for _ in range(3000):e.step()
    assert np.linalg.norm(e.data.site_xpos[e.model.site('left_hand').id]-e.target)<.01
    assert e.metrics()['foot_slip_m']<.02
    assert e.metrics()['com_error_m']<.03
    assert e.data.qpos[2]>.55

def test_reference_has_rest_endpoints():
    e=ReachingExperiment()
    for t in (0,1,3,5):
        e.data.time=t
        p,v,a=e.reference()
        np.testing.assert_allclose(v,0,atol=1e-12)
        np.testing.assert_allclose(a,0,atol=1e-12)
    with pytest.raises(ValueError):ReachingExperiment(3)

def test_noise_does_not_mutate_truth():
    e=ReachingExperiment()
    observer=ObservedController('posture',4,.0001)
    q=e.data.qpos.copy();v=e.data.qvel.copy()
    observer.solve(e.data)
    np.testing.assert_array_equal(q,e.data.qpos)
    np.testing.assert_array_equal(v,e.data.qvel)
    assert not np.array_equal(q,observer.observation.qpos)

def test_paired_conditions_and_impulse(tmp_path):
    cfg=dict(duration_s=2.,push_start_s=.5,push_duration_s=.1,recovery_dwell_s=.3,
             recovery_com_m=.005,recovery_tilt_rad=.03,recovery_speed_m_s=.02)
    regime=dict(name='tiny',force_n=.1,mass_scale=1.,noise_std=0.)
    wbc=trial(cfg,regime,42,'wbc',tmp_path)
    baseline=trial(cfg,regime,42,'posture',tmp_path)
    assert wbc['initial_waist_offset_rad']==baseline['initial_waist_offset_rad']
    assert wbc['force_world_n']==baseline['force_world_n']
    assert wbc['completed']
    assert np.linalg.norm(wbc['applied_impulse_ns'])==pytest.approx(.01,abs=1e-9)
    assert not (baseline['censored'] and baseline['recovered'])
