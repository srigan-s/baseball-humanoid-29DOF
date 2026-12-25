import copy
import numpy as np
import pytest
from humanoid_wbc.estimation.eskf import ESKF
from humanoid_wbc.estimation.so3 import exp
from humanoid_wbc.estimation.cpp_eskf import CppESKF
from humanoid_wbc.simulation.estimated import EstimatedExperiment,estimator_config,yaw_error
from humanoid_wbc.tasks.balance import trial


def test_mpc_estimated_feedback_recovers_planted_push():
    result=trial('mpc',42,5.)
    assert result['completed'] and result['recovery_s'] is not None
    assert result['max_slip_m'] < .02
    assert result['min_command_margin_m'] >= 0
    assert len(result['solves']) == 100
    assert all(s['feasible'] for s in result['solves'])


def test_initial_encoder_is_not_an_independent_contact_update():
    e=EstimatedExperiment()
    for _ in range(3):
        e.step()
    fusion=e.feedback.fusion
    assert fusion.contact_sample.timestamp == fusion.encoders.timestamp == 0
    assert fusion.filter.accepted == fusion.filter.rejected == 0
    for _ in range(5):
        e.step()
    assert fusion.filter.accepted > 0


def test_oracle_continues_after_diagnostic_timeout():
    cfg=estimator_config()
    cfg['sensors']['dropout_windows']=[dict(kind='imu',start=.1,end=.2)]
    e=EstimatedExperiment(mode='oracle',config=cfg)
    for _ in range(150):
        e.step()
    assert 'Stale IMU' in e.observer_failure
    assert e.data.time == pytest.approx(.3)


def test_wrapped_yaw_is_independent_of_roll():
    estimate=exp([0,0,-np.pi+.02])@exp([.4,0,0])
    truth=exp([0,0,np.pi-.01])
    assert yaw_error(estimate,truth) == pytest.approx(.03)


def test_cpp_filter_full_fixture_parity():
    feet=np.array([[.02,.11,-.75],[.02,-.11,-.75]])
    python=ESKF([0,0,.79],exp([.02,-.01,.03]),feet)
    native=CppESKF([0,0,.79],exp([.02,-.01,.03]),feet)
    rng=np.random.default_rng(27)
    for i in range(300):
        gyro=rng.normal(0,.001,3);accel=np.array([0,0,9.81])+rng.normal(0,.01,3)
        contacts=(i<150 or i>200,True)
        python.propagate(gyro,accel,.002,contacts);native.propagate(gyro,accel,.002,contacts)
        if i%5==0:
            for side in range(2):
                r=feet[side]+rng.normal(0,1e-5,3)
                assert python.correct_contact(r,side,trusted=contacts[side])==native.correct_contact(r,side,trusted=contacts[side])
        for a,b in zip(vars(python.state).values(),vars(native.state).values()):
            np.testing.assert_allclose(a,b,atol=2e-10,rtol=1e-9)
        np.testing.assert_allclose(python.P,native.P,atol=2e-12,rtol=1e-8)
    assert np.linalg.eigvalsh(native.P).min()>-1e-12


@pytest.mark.parametrize('task,duration',[('stand',10.),('reach',6.)])
def test_estimated_feedback_standing_and_reaching(task,duration):
    experiment=EstimatedExperiment('eskf',task,seed=42)
    for _ in range(round(duration/.002)):experiment.step()
    a=np.asarray(experiment.rows)
    assert np.sqrt(np.mean(np.sum(a[:,1:4]**2,axis=1)))<.03
    assert np.sqrt(np.mean(np.sum(a[:,7:10]**2,axis=1)))<.05
    assert experiment.data.qpos[2]>.55
    assert experiment.feedback.fusion.filter.accepted>100
    assert np.linalg.eigvalsh(experiment.feedback.fusion.filter.P).min()>-1e-12
    if task=='reach':
        hand=experiment.data.site_xpos[experiment.model.site('left_hand').id]
        assert np.linalg.norm(hand-experiment.target)<.01


def test_native_estimated_control_smoke():
    experiment=EstimatedExperiment('eskf','stand',backend='cpp')
    for _ in range(500):experiment.step()
    assert experiment.failure is None
    assert experiment.feedback.fusion.filter.accepted>0


def test_imu_dropout_watchdog_and_restart():
    cfg=estimator_config()
    cfg['sensors']['dropout_windows']=[dict(kind='imu',start=.1,end=.2)]
    e=EstimatedExperiment(config=cfg)
    with pytest.raises(RuntimeError,match='Stale IMU'):
        for _ in range(150):e.step()
    assert np.all(e.data.ctrl==0)
    e.reset()
    assert e.failure is None
    assert e.step_count==0


def test_no_truth_mutation_and_no_controller_oracle_api():
    e=EstimatedExperiment()
    for _ in range(10):e.step()
    q=e.data.qpos.copy();v=e.data.qvel.copy()
    assert not hasattr(e.feedback,'oracle')
    e.feedback.command(float(e.data.time)-.002)
    np.testing.assert_array_equal(q,e.data.qpos);np.testing.assert_array_equal(v,e.data.qvel)
