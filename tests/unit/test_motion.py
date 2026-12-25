import mujoco
import numpy as np
import pytest

from humanoid_wbc.control.motion import (HandPath, Limits, MotionPlanner, Pose,
                                         Status, TaskGoal, hand_pose)
from humanoid_wbc.estimation.so3 import exp, log
from humanoid_wbc.simulation.estimated import EstimatedExperiment


@pytest.fixture
def setup():
    c = EstimatedExperiment().feedback
    start = hand_pose(c.data, 'left')
    target = Pose(start.position+[.025,0,.012], exp([0,.02,0])@start.rotation)
    return c, TaskGoal('left',target)


def test_world_twist_and_acceleration():
    start = Pose(np.zeros(3), exp([.1,.2,0]))
    end = Pose(np.ones(3), exp([.2,0,-.3])@start.rotation)
    velocity = np.array([.1,0,0,.1,.3,.2])
    path = HandPath(start,end,velocity,np.zeros(6),None,2.)
    np.testing.assert_allclose(path.sample(0,0).velocity,velocity,atol=1e-10)
    final = path.sample(2,2)
    np.testing.assert_allclose(final.pose.rotation,end.rotation,atol=1e-10)
    np.testing.assert_allclose(final.pose.position,end.position)
    np.testing.assert_allclose([final.velocity,final.acceleration],0,atol=1e-10)
    h = 1e-5
    a,b,c = [path.sample(t,t) for t in (.7-h,.7,.7+h)]
    omega = log(c.pose.rotation@a.pose.rotation.T)/(2*h)
    np.testing.assert_allclose(omega,b.velocity[3:],atol=1e-8)
    np.testing.assert_allclose((c.velocity-a.velocity)/(2*h),b.acceleration,atol=1e-8)


def test_replan_reaches_requested_orientation_despite_tracking_lag():
    start = Pose(np.zeros(3), np.eye(3))
    target = Pose(np.zeros(3), exp([0., .1, 0.]))
    previous = HandPath(start, target, np.zeros(6), np.zeros(6), None, 2.).sample(1., 1.)
    measured = Pose(np.zeros(3), exp([.02, .03, 0.]))
    replanned = HandPath(measured, target, np.zeros(6), np.zeros(6), previous, 2.)
    np.testing.assert_allclose(replanned.sample(0., 1.).pose.rotation, previous.pose.rotation, atol=1e-10)
    np.testing.assert_allclose(replanned.sample(2., 3.).pose.rotation, target.rotation, atol=1e-10)


def test_retiming_and_continuous_interrupt(setup):
    c,goal = setup
    p = MotionPlanner(c.model)
    assert p.plan(c.data,TaskGoal('left',goal.target,.1))
    assert p.duration > .1
    for t in np.linspace(0,p.duration,101):
        assert np.max(abs(p.joint(t,nu=1))) <= p.limits.joint_speed
        assert np.max(abs(p.joint(t,nu=2))) <= p.limits.joint_acceleration
    c.data.time = .25
    before = p.update(c.data,c.core.reference)['left']
    joint = [p.joint(.25,nu=i) for i in range(3)]
    p.cancel(c.data)
    after = p.update(c.data,c.core.reference)['left']
    assert p.status == Status.CANCELLED
    np.testing.assert_allclose(after.pose.rotation,before.pose.rotation,atol=1e-9)
    np.testing.assert_allclose(after.pose.position,before.pose.position,atol=1e-9)
    np.testing.assert_allclose(after.velocity,before.velocity,atol=1e-9)
    np.testing.assert_allclose(after.acceleration,before.acceleration,atol=1e-9)
    np.testing.assert_allclose([p.joint(0,nu=i) for i in range(3)],joint,atol=1e-9)


def test_reject_singular_and_obstructed_paths(setup):
    c,goal = setup
    singular = MotionPlanner(c.model,Limits(min_singular=.02))
    assert not singular.plan(c.data,goal)
    assert singular.reason == 'Near singularity'
    obstacle = (goal.target.position+[.045,0,0],.005)
    blocked = MotionPlanner(c.model,obstacles=[obstacle])
    assert not blocked.plan(c.data,goal)
    assert 'Collision along' in blocked.reason
    assert blocked.status == Status.REJECTED and not blocked.paths


def test_unreachable_replan_preserves_current_goal(setup):
    c,goal = setup
    p = MotionPlanner(c.model)
    assert p.plan(c.data,goal)
    impossible = TaskGoal('left',Pose(np.array([2.,0.,1.]),np.eye(3)))
    assert not p.plan(c.data,impossible)
    assert p.status == Status.ACTIVE and p.goal is goal
    c.data.time = p.duration+.6
    p.update(c.data,c.core.reference)
    assert p.status == Status.FAILED and p.reason == 'Tracking timeout'


def test_invalid_goals(setup):
    _,goal = setup
    with pytest.raises(ValueError,match='relative'):
        TaskGoal('both',goal.target)
    with pytest.raises(ValueError,match='positive|Positive'):
        TaskGoal('right',goal.target,duration_s=-1)
    with pytest.raises(ValueError,match='SO'):
        Pose(np.zeros(3),-np.eye(3))


def test_outward_motion_at_joint_limit_is_rejected(setup):
    c,_ = setup
    joint = c.model.joint('left_wrist_yaw_joint')
    c.data.qpos[joint.qposadr[0]] = joint.range[1]
    c.data.qvel[joint.dofadr[0]] = .01
    mujoco.mj_forward(c.model,c.data)
    p = MotionPlanner(c.model)
    assert not p.plan(c.data,TaskGoal('left',hand_pose(c.data,'left')))
    assert p.reason == 'Joint limit'
