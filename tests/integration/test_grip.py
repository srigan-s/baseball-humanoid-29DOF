import mujoco
import numpy as np
import pytest

from humanoid_wbc.control.grip import READY, SPEED
from humanoid_wbc.control.motion import Pose
from humanoid_wbc.simulation.grip import GripExperiment
from humanoid_wbc.tasks.grip import run


def test_bilateral_contact_supports_free_bat_then_opening_fingers_drops_it():
    e = GripExperiment()
    m, d = e.model, e.data
    bat = m.body('bat')
    assert m.neq == 0 and bat.parentid[0] == 0
    assert m.joint('bat_free').type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert bat.mass[0] == pytest.approx(.9) and np.all(bat.inertia > 0)
    initial = d.qpos.copy()
    for _ in range(400):
        e.step()
        np.testing.assert_array_equal(d.xfrc_applied, 0.)
        np.testing.assert_array_equal(d.qfrc_applied, 0.)
    upward = e.forces()[:, 1]
    assert np.all(upward > 1.)
    assert upward.sum() == pytest.approx(.9*9.81, abs=.15)
    height = d.body('bat').xpos[2]
    e.set_open(True)
    for _ in range(300):
        e.step()
    np.testing.assert_array_equal(e.forces(), 0.)
    assert height-d.body('bat').xpos[2] == pytest.approx(.5*9.81*.3**2, abs=.005)
    e.reset()
    np.testing.assert_allclose(d.qpos, initial)
    assert max(e.errors()) < 1e-6
    e.step()
    assert np.all(e.forces()[:, 0] > 0.)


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
    assert min(report['min_left_normal_n'], report['min_right_normal_n']) > 0.
    assert report['mean_left_up_n']+report['mean_right_up_n'] == pytest.approx(.9*9.81, abs=.05)
    assert .128 < report['min_hand_spacing_m'] <= report['peak']['hand_spacing_m'] < .132
    assert report['peak']['bat_displacement_m'] > .06
    assert report['final_bat_error_m'] < .002
    assert report['peak']['arm_speed_rad_s'] < SPEED
    assert report['peak']['grip_error_m'] < .005
    assert report['peak']['grip_error_rad'] < .05
    assert report['peak']['bat_error_m'] < .005
    assert report['peak']['torque_fraction'] <= 1.
