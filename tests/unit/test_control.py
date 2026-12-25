import mujoco
import numpy as np
import pytest
from scipy.linalg import expm
from humanoid_wbc.control.joint_pd import joint_pd, require_torque_motors, gravity_torque
from humanoid_wbc.control.lipm import LIPM, cop_command, simulate_axis, recovery_time
from humanoid_wbc.control.lqr import discrete_lqr
from humanoid_wbc.control.trajectory import quintic_blend
from humanoid_wbc.simulation.model import reset_data
from humanoid_wbc.simulation.variants import load_variant
from humanoid_wbc.simulation.robot_interface import RobotInterface


def test_pd_sign_damping_saturation_and_input_guard():
    command = joint_pd([0, 0], [0, 2], [1, 0], [0, 0], 10, 2, [[-5, 5], [-5, 5]])
    np.testing.assert_allclose(command.requested, [10, -4])
    np.testing.assert_allclose(command.torque, [5, -4])
    assert command.saturated.tolist() == [True, False]
    with pytest.raises(ValueError):
        joint_pd([float("nan")], [0], [0], [0], 1, 1, [[-1, 1]])


def test_explicit_motor_mapping_and_gravity_sign():
    model = load_variant("fixed-torque")
    require_torque_motors(model)
    data = reset_data(model)
    gravity = gravity_torque(model, data.qpos)
    matrix = RobotInterface(model).actuation_matrix()
    np.testing.assert_allclose(matrix, np.eye(model.nv), atol=1e-14)
    data.ctrl[:] = np.linspace(-1, 1, model.nu)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.qfrc_actuator, matrix @ data.ctrl, atol=1e-12)
    np.testing.assert_allclose(gravity, data.qfrc_bias, atol=1e-12)
    # Gravity bias equals gradient of gravitational potential, independently
    # measured from body CoM positions at nearby configurations.
    j = model.joint("left_shoulder_pitch_joint").qposadr[0]
    potentials = []
    for sign in (-1, 1):
        scratch = reset_data(model)
        scratch.qpos[j] += sign * 1e-6
        mujoco.mj_forward(model, scratch)
        potentials.append(-np.sum(model.body_mass[:, None] * scratch.xipos * model.opt.gravity))
    assert gravity[j] == pytest.approx((potentials[1]-potentials[0]) / 2e-6, abs=1e-7)
    with pytest.raises(ValueError):
        require_torque_motors(load_variant("fixed-position"))


def test_lipm_sign_and_zoh_against_analytic_solution():
    model = LIPM()
    a, b = model.continuous_matrices()
    assert (a @ [0.1, 0] + b[:, 0] * 0)[1] > 0
    assert (a @ [0.1, 0] + b[:, 0] * 0.2)[1] < 0
    ad, bd = model.discrete_matrices()
    omega = np.sqrt(model.gravity/model.height)
    expected = np.array([[np.cosh(omega*model.dt), np.sinh(omega*model.dt)/omega],
                         [omega*np.sinh(omega*model.dt), np.cosh(omega*model.dt)]])
    np.testing.assert_allclose(ad, expected, atol=1e-14)
    np.testing.assert_allclose(ad @ [0.04, 0] + bd[:, 0]*0.04, [0.04, 0], atol=1e-14)
    np.testing.assert_allclose(ad, expm(a*model.dt), atol=1e-14)


def setup_lqr():
    model = LIPM()
    a, b = model.discrete_matrices()
    q, r = np.diag([10., 1.]), np.ones((1, 1))
    k, p, poles = discrete_lqr(a, b, q, r)
    return model, a, b, q, r, k, p, poles


def test_lqr_riccati_residual_poles_and_feedback_sign():
    model, a, b, q, r, k, p, poles = setup_lqr()
    residual = a.T@p@a - p - a.T@p@b@np.linalg.solve(r+b.T@p@b, b.T@p@a) + q
    assert np.linalg.norm(residual) < 1e-9
    assert np.max(np.abs(poles)) < 1 < np.max(np.abs(np.linalg.eigvals(a)))
    command, clipped = cop_command([0.01, 0.], 0., k, [-0.12, 0.12])
    assert command > 0.01 and not clipped  # move CoP beyond CoM to accelerate back
    with pytest.raises(ValueError):
        discrete_lqr(a, b, q, -r)


@pytest.mark.parametrize("initial,bounds,impulse", [(0.02, [-.12, .12], 1.5/35), (.01, [-.06, .06], .5/35)])
def test_lipm_recovers_offsets_and_impulses(initial, bounds, impulse):
    model, _, _, _, _, gain, _, _ = setup_lqr()
    for delta_velocity in (0., impulse):
        sim = simulate_axis(model, [initial, 0.], gain, bounds, delta_velocity=delta_velocity)
        recovery = recovery_time(sim["time"], sim["state"], 1., .002, .005, .5)
        assert recovery is not None
        assert abs(sim["state"][-1, 0]) < .002
        assert abs(sim["state"][-1, 1]) < .005
        assert np.all((sim["cop"] >= bounds[0]) & (sim["cop"] <= bounds[1]))
    open_loop = simulate_axis(model, [initial, 0.], gain, bounds, controlled=False)
    assert abs(open_loop["state"][-1, 0]) > 10*initial


def test_outside_support_clips_and_does_not_fabricate_recovery():
    model, _, _, _, _, gain, _, _ = setup_lqr()
    sim = simulate_axis(model, [.3, 0], gain, [-.12, .12])
    assert sim["clipped"].all()
    assert np.max(sim["cop"]) <= .12
    assert recovery_time(sim["time"], sim["state"], 0, .002, .005, .5) is None
    with pytest.raises(ValueError, match="Infeasible"):
        cop_command([0, 0], .3, gain, [-.12, .12])


def test_recovery_requires_continuous_dwell():
    times = np.arange(10)*.1
    states = np.zeros((10, 2))
    states[4, 0] = 1
    assert recovery_time(times, states, 0., .01, .01, .5) is None
    assert recovery_time(times, states, 0., .01, .01, .3) == 0.


def test_rest_to_rest_trajectory():
    assert quintic_blend(-1, 1) == (0, 0)
    assert quintic_blend(2, 1) == (1, 0)
    assert quintic_blend(.5, 1) == pytest.approx((.5, 1.875))


@pytest.mark.parametrize("reference,bounds", [(.01, [-.12, .12]), (.005, [-.06, .06])])
def test_lipm_tracks_nonzero_reference_step(reference, bounds):
    model, _, _, _, _, gain, _, _ = setup_lqr()
    sim = simulate_axis(model, [0, 0], gain, bounds, reference=reference)
    assert sim["state"][-1, 0] == pytest.approx(reference, abs=1e-6)
    assert abs(sim["state"][-1, 1]) < 1e-6
    assert recovery_time(sim["time"], sim["state"] - [reference, 0], 0., .002, .005, .5) is not None
