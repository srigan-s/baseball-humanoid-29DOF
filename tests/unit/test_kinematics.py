import mujoco
import numpy as np
import pytest
from humanoid_wbc.kinematics.fk import planar_fk
from humanoid_wbc.kinematics.jacobian import site_jacobian, finite_difference_jacobian, wrench_to_generalized_force
from humanoid_wbc.kinematics.ik import solve_position_ik
from humanoid_wbc.simulation.model import reset_data
from humanoid_wbc.simulation.variants import load_variant, arm_joints
from humanoid_wbc.simulation.robot_interface import RobotInterface


@pytest.fixture(scope="module")
def floating():
    return load_variant("floating-kinematics")


@pytest.fixture(scope="module")
def fixed():
    return load_variant("fixed-position")


@pytest.mark.parametrize("q", [[0, 0], [0.3, -0.8], [1.2, 0.7], [-2, 1]])
def test_independent_transform_fk_against_engine(q):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
    <body><joint axis="0 0 1"/><geom size="0.01" mass="1"/>
      <body pos="0.4 0 0"><joint axis="0 0 1"/><geom size="0.01" mass="1"/>
        <site name="tip" pos="0.3 0 0"/>
      </body></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    transform = planar_fk(q)
    np.testing.assert_allclose(transform[:3, 3], data.site_xpos[0], atol=1e-12)
    np.testing.assert_allclose(transform[:3, :3], data.site_xmat[0].reshape(3, 3), atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("frame", ["left_hand", "right_hand", "left_foot", "right_foot"])
def test_spatial_jacobian_in_floating_tangent_space(floating, seed, frame):
    data = reset_data(floating)
    rng = np.random.default_rng(seed)
    mujoco.mj_integratePos(floating, data.qpos, rng.normal(size=floating.nv), 0.05)
    mujoco.mj_forward(floating, data)
    analytic = site_jacobian(floating, data, frame)
    finite = finite_difference_jacobian(floating, data, frame)
    np.testing.assert_allclose(analytic, finite, atol=2e-7, rtol=2e-6)
    assert np.linalg.norm(data.qpos[3:7]) == pytest.approx(1)


def test_wrench_virtual_work_and_unactuated_base(floating):
    data = reset_data(floating)
    interface = RobotInterface(floating)
    jac = site_jacobian(floating, data, "left_hand")
    wrench = np.array([2, 3, -1, 0.1, -0.2, 0.3])
    generalized = wrench_to_generalized_force(jac, wrench)
    velocity = np.random.default_rng(4).normal(size=floating.nv)
    assert generalized @ velocity == pytest.approx(wrench @ (jac @ velocity))
    force, residual = interface.project_generalized_force(generalized)
    np.testing.assert_allclose(interface.actuation_matrix() @ force + residual, generalized)
    np.testing.assert_allclose(residual[6:], 0, atol=1e-12)
    assert np.linalg.norm(residual[:6]) > 0
    saved = interface.state(data)
    data.qpos[:] = 0
    assert np.any(saved.q != 0)  # state owns copies


def test_fixed_variant_preserves_reference_and_locks_legs(floating, fixed):
    d1, d2 = reset_data(floating), reset_data(fixed)
    assert (fixed.nq, fixed.nv, fixed.nu) == (14, 14, 14)
    for frame in ["left_hand", "right_hand", "left_foot", "right_foot"]:
        np.testing.assert_allclose(d1.site_xpos[floating.site(frame).id], d2.site_xpos[fixed.site(frame).id], atol=1e-12)
    before = d2.site_xpos[fixed.site("left_foot").id].copy()
    d2.qpos[:] += 0.1
    mujoco.mj_forward(fixed, d2)
    np.testing.assert_allclose(before, d2.site_xpos[fixed.site("left_foot").id], atol=1e-12)


@pytest.mark.parametrize("offset", [[0.04, 0.02, 0.02], [0.02, -0.02, 0.04], [-0.02, 0.04, 0.01]])
def test_ik_reachable_and_joint_subset(fixed, offset):
    data = reset_data(fixed)
    target = data.site_xpos[fixed.site("left_hand").id] + offset
    result = solve_position_ik(fixed, data.qpos, "left_hand", target, arm_joints())
    assert result.success and result.error_m < 1e-4
    np.testing.assert_array_equal(result.q[7:], data.qpos[7:])
    assert np.all(result.q >= fixed.jnt_range[:, 0]) and np.all(result.q <= fixed.jnt_range[:, 1])


def test_ik_unreachable_and_singular_stay_finite(fixed):
    data = reset_data(fixed)
    data.qpos[:] = 0
    result = solve_position_ik(fixed, data.qpos, "left_hand", [10, 10, 10], arm_joints())
    assert not result.success
    assert result.reason in ("iteration_limit", "stalled_or_unreachable")
    assert np.isfinite(result.q).all()
    assert np.all(result.q >= fixed.jnt_range[:, 0]) and np.all(result.q <= fixed.jnt_range[:, 1])
    with pytest.raises(ValueError):
        solve_position_ik(fixed, data.qpos, "left_hand", [float("nan"), 0, 0], arm_joints())


def test_damped_ik_at_rank_deficient_straight_arm():
    model = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/>
    <worldbody><body><joint name="j0" axis="0 0 1" range="-3.14 3.14"/>
    <geom size="0.01" mass="1"/><body pos="0.4 0 0">
    <joint name="j1" axis="0 0 1" range="-3.14 3.14"/><geom size="0.01" mass="1"/>
    <site name="tip" pos="0.3 0 0"/></body></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert np.linalg.matrix_rank(site_jacobian(model, data, "tip")[:3]) == 1
    result = solve_position_ik(model, data.qpos, "tip", [.8, 0, 0], ["j0", "j1"])
    assert not result.success
    assert result.reason == "stalled_or_unreachable"
    assert np.isfinite(result.q).all()
