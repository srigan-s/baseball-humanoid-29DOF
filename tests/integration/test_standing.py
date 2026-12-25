import mujoco
import numpy as np
import pytest
from humanoid_wbc.simulation.standing import StandingExperiment
from humanoid_wbc.control.joint_pd import require_torque_motors


def test_floating_motor_interface():
    e=StandingExperiment();m=e.model;d=e.data
    assert (m.nq,m.nv,m.nu)==(36,35,29)
    assert m.neq==0
    require_torque_motors(m)
    d.ctrl[:]=np.linspace(-.1,.1,m.nu)
    mujoco.mj_forward(m,d)
    np.testing.assert_allclose(d.qfrc_actuator,e.controller.B@d.ctrl,atol=1e-12)
    np.testing.assert_array_equal(d.qfrc_applied,0)
    np.testing.assert_array_equal(d.xfrc_applied,0)

@pytest.mark.parametrize('offset',[0,.02,-.02])
def test_ten_seconds_unassisted_standing(offset):
    e=StandingExperiment(offset=offset)
    for _ in range(5000):
        e.step()
        assert np.all(e.data.ctrl>=e.model.actuator_ctrlrange[:,0])
        assert np.all(e.data.ctrl<=e.model.actuator_ctrlrange[:,1])
    metrics=e.metrics()
    assert e.data.time==pytest.approx(10.)
    assert metrics['height_m']>.55
    assert metrics['foot_slip_m']<.02
    assert metrics['com_error_m']<.03
    assert metrics['left_load_n']>0 and metrics['right_load_n']>0
    assert e.controller.residual<.005
    assert not any(w.number for w in e.data.warning)
    assert np.all(e.data.xfrc_applied==0)


def test_contact_loss_stops_without_force_fallback():
    e=StandingExperiment();e.data.qpos[2]+=.1
    mujoco.mj_forward(e.model,e.data)
    with pytest.raises(RuntimeError,match='contact assumption lost'):e.step()
    assert np.all(e.data.ctrl==0)
    assert e.failure is not None


def test_fall_guard_and_reset():
    e=StandingExperiment();e.data.qpos[2]=.4
    mujoco.mj_forward(e.model,e.data)
    with pytest.raises(RuntimeError,match='Fall'):e.step()
    e.reset()
    assert e.failure is None and e.step_count==0
    e.step()


def test_foot_rate_is_damped_without_incompatible_corner_accelerations():
    e = StandingExperiment()
    m, d = e.model, e.data
    d.joint('left_ankle_roll_joint').qvel[0] = .05
    mujoco.mj_forward(m, d)
    e.controller.solve(d)
    angular = np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, None, angular, m.body('left_ankle_roll_link').id)
    # Only one moving hinge, so the world rotation axis is constant.
    np.testing.assert_allclose(angular @ e.controller.last[:m.nv], -20*(angular @ d.qvel), atol=1e-5)
    forces = e.controller.last[m.nv+m.nu:].reshape(8, 3)
    assert np.all((forces[:, 2] >= -1e-5) & (forces[:, 2] <= 200+1e-5))
    assert np.all(abs(forces[:, :2]) <= .6/np.sqrt(2)*forces[:, 2:]+1e-5)


def test_contact_jdot_tangent_difference():
    e=StandingExperiment();m=e.model;d=e.data;c=e.controller
    d.qvel[:]=np.random.default_rng(4).normal(0,.02,m.nv)
    j,_=c.jacobians(d)
    values=[]
    for dt in (-1e-6,1e-6):
        scratch=mujoco.MjData(m);scratch.qpos[:]=d.qpos
        mujoco.mj_integratePos(m,scratch.qpos,d.qvel,dt)
        mujoco.mj_forward(m,scratch)
        values.append(c.jacobians(scratch)[0])
    forward=(values[1]-j)@d.qvel/1e-6
    central=(values[1]-values[0])@d.qvel/2e-6
    np.testing.assert_allclose(forward,central,atol=1e-7)
