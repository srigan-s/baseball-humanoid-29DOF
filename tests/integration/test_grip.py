import mujoco
import numpy as np
import pytest

from humanoid_wbc.control.grip import GRASPS, READY, SPEED, compose
from humanoid_wbc.control.motion import Pose, hand_pose
from humanoid_wbc.simulation.grip import GripExperiment
from humanoid_wbc.simulation.variants import load_variant
from humanoid_wbc.tasks.grip import run


def test_bat_is_a_single_loaded_wrist_child_and_reset_restores_grasp():
    e = GripExperiment()
    m, d = e.model, e.data
    bat = m.body('bat')
    assert m.neq == 0 and bat.jntnum[0] == 0 and m.nv == 35
    assert bat.parentid[0] == m.body('left_wrist_yaw_link').id
    assert np.all(bat.inertia > 0)
    bare = load_variant('floating-torque')
    unloaded = mujoco.MjData(bare)
    unloaded.qpos[:] = d.qpos
    mujoco.mj_forward(bare, unloaded)
    assert m.body_mass.sum()-bare.body_mass.sum() == pytest.approx(.9)
    assert np.linalg.norm((d.qfrc_bias-unloaded.qfrc_bias)[e.controller.motion.v[:7]]) > 1.
    initial = d.qpos.copy()
    for _ in range(50):
        e.step()
        np.testing.assert_array_equal(d.xfrc_applied, 0.)
        np.testing.assert_array_equal(d.qfrc_applied, 0.)
        pose = compose(Pose(d.body('bat').xpos, d.body('bat').xmat.reshape(3, 3)), GRASPS['left'])
        np.testing.assert_allclose(pose.position, hand_pose(d, 'left').position, atol=1e-10)
    e.reset()
    np.testing.assert_allclose(d.qpos, initial)
    assert max(e.errors()) < 1e-6


def test_coupled_ik_obeys_rate_bounds_and_rejects_unreachable_pose():
    e = GripExperiment()
    motion = e.controller.motion
    before = e.data.qpos.copy()
    for t in np.arange(0., 2.51, motion.dt):
        previous = motion.plan.qpos[motion.q].copy()
        bat, points = motion.command(t)
        motion.advance(bat)
        assert max(abs(motion.plan.qpos[motion.q]-previous)) <= SPEED*motion.dt+1e-7
        assert np.linalg.norm(points['right'].pose.position-points['left'].pose.position) == pytest.approx(.13)
    assert np.linalg.norm(bat.position-READY.position) > .06
    assert np.linalg.norm(bat.rotation-READY.rotation) > .2
    with pytest.raises(RuntimeError, match='grasp|Grasp'):
        motion.advance(Pose([2., 0., 1.], READY.rotation))
    np.testing.assert_array_equal(e.data.qpos, before)


def test_unsupported_reposition_and_return(tmp_path):
    report = run(tmp_path)
    assert report['passed'], report
    assert report['duration_s'] == pytest.approx(6.)
    assert report['min_joint_margin_rad'] > 0.
    assert .128 < report['min_hand_spacing_m'] <= report['peak']['hand_spacing_m'] < .132
    assert report['peak']['bat_displacement_m'] > .06
    assert report['final_bat_error_m'] < .002
    assert report['peak']['arm_speed_rad_s'] < SPEED
    assert report['peak']['grip_error_m'] < .005
    assert report['peak']['grip_error_rad'] < .05
    assert report['peak']['bat_error_m'] < .005
    assert report['peak']['torque_fraction'] <= 1.
