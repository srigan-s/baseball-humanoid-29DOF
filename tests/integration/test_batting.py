import numpy as np

from humanoid_wbc.estimation.so3 import log
from humanoid_wbc.simulation.at_bat import AtBat, CONTACT_Y, MAX_DELAY, RELEASE, UPDATE
from humanoid_wbc.simulation.batting import Batting, Pitch, Pitched, PLATE
from humanoid_wbc.tasks.batting import evaluate
from humanoid_wbc.tasks.curriculum import scenario, promoted


def test_cross_plate_swing_returns_machine_pitch_and_resets():
    poses, updates = {}, []

    class MeasuredAtBat(AtBat):
        def step(self):
            phase, delay, time = self.phase, self.swing.delay, self.data.time
            if self.step_count % 10 == 0:
                self.data.xfrc_applied[:] = 0.  # Passive viewer sync.
            super().step()
            if self.step_count == self.release_step:
                np.testing.assert_allclose(self.ball.qpos, loaded, atol=1e-9)
            if self.step_count == self.release_step+225:
                assert self.released and not self.ball_force.any()
                np.testing.assert_allclose(self.ball.qpos[1]-CONTACT_Y, 30*.3048, atol=1e-8)
                np.testing.assert_allclose(self.ball.qvel[1], -40.64, atol=1e-8)
            if self.swing.delay != delay:
                updates.append(time)
            if phase != self.phase and self.phase in ('SWING', 'RECOVER'):
                axis = self.data.body('bat').xmat.reshape(3, 3)[:, 1]
                poses[self.phase] = (self.data.geom('barrel').xpos[2], np.arctan2(axis[1], axis[0]),
                                     self.data.body('pelvis').xmat[3])

    scene = MeasuredAtBat()
    loaded = scene.ball.qpos.copy()
    np.testing.assert_allclose(loaded[1]-CONTACT_Y, 60*.3048)
    np.testing.assert_allclose(scene.model.body('baseball').mass, .020)
    result = evaluate(scene, scene.replay_time)
    assert result['passed'] and result['fair'] and not result['self_contact'], result
    assert not result['torque_violation'] and not result['joint_violation']
    assert result['peak_slip_m'] < .002
    for phase, sign in [('SWING', -1), ('RECOVER', 1)]:
        height, yaw, hip = poses[phase]
        assert height > 1.4 and sign*yaw > 1.5 and sign*hip > .1
    assert result['first_collision']['geom'] == 'barrel'
    assert abs(result['contact']['time_s']-RELEASE-.45) < .002
    assert 0 < scene.peak_overlap < .05*scene.model.geom('ball').size[0]
    assert 0 < result['min_normal_n'] <= scene.impact_min_normal
    assert result['contact']['velocity_m_s'][1] > 1.8 and scene.exit[1] > 1.
    np.testing.assert_allclose(updates, [UPDATE], atol=1e-9, rtol=0)
    assert scene.filter.accepted >= 20 and 0 < abs(scene.swing.delay) <= MAX_DELAY
    assert scene.controller.balance.records and all(r['feasible'] for r in scene.controller.balance.records)
    assert not scene.ball_force.any()
    scene.reset()
    assert not scene.released and scene.hit is None and scene.swing.delay == 0.
    np.testing.assert_allclose(scene.ball.qpos, loaded)


def test_regulation_mass_pitch_stops_on_substep_grip_loss():
    scene = AtBat(regulation_ball=True)
    dt = scene.model.opt.timestep
    np.testing.assert_allclose(scene.model.body('baseball').mass, .145)
    np.testing.assert_allclose(scene.ball.qpos[1]-CONTACT_Y, 60*.3048)
    result = evaluate(scene, scene.replay_time)
    assert result['first_collision']['geom'] == 'barrel'
    assert not result['passed'] and result['failure'] == 'Grasp lost during impact'
    assert result['min_normal_n'] == 0 and not scene.data.ctrl.any()
    assert scene.model.opt.timestep == dt
    scene.reset()
    assert scene.failure is None and not scene.released


def test_swing_twist_and_acceleration_follow_retimed_grasp():
    swing = AtBat().swing
    swing.delay = -MAX_DELAY
    dt = 1e-5
    for t in (UPDATE+.06, UPDATE+.17, 3.35):
        before, current, after = [swing.command(time)[1] for time in (t-dt, t, t+dt)]
        for side, point in current.items():
            a, b = before[side], after[side]
            twist = np.r_[b.pose.position-a.pose.position, log(b.pose.rotation@a.pose.rotation.T)]/(2*dt)
            np.testing.assert_allclose(point.velocity, twist, atol=1e-7)
            np.testing.assert_allclose(point.acceleration, (b.velocity-a.velocity)/(2*dt), atol=1e-6)


def test_tee_requires_barrel_contact_and_recovers():
    scene = Batting()
    for _ in range(500):
        scene.step()
    np.testing.assert_allclose(scene.ball.qpos[:3], PLATE, atol=.0001)
    assert scene.hit is None
    result = evaluate(scene, 2.8)
    assert result['passed'], result
    assert scene.phases == ['READY', 'WINDUP', 'SWING', 'CONTACT', 'FOLLOW_THROUGH', 'RECOVER', 'READY']
    assert scene.hit['velocity_m_s'][0] > .3
    assert scene.exit[0] > .3
    assert scene.ball.qpos[0] > PLATE[0]+.1
    scene.reset()
    assert scene.hit is None and scene.exit is None


def test_interception_retimes_and_declines_unreachable_pitch():
    early = Pitched(Pitch(1.32), 44)
    result = evaluate(early, 2.9)
    assert result['passed'], result
    assert abs(result['timing_error_s']) < .025
    late = Pitched(Pitch(1.18), 42)
    wide = Pitched(Pitch(lateral=.3), 42)
    for _ in range(600):
        late.step()
        wide.step()
    assert late.plan.start > early.plan.start+.07
    assert wide.plan is None and wide.phases == ['READY']


def test_mpc_and_bat_task_keep_both_feet_loaded(tmp_path):
    scene = Pitched(Pitch(1.25), 43, 'mpc')
    result = evaluate(scene, 2.9, tmp_path)
    assert result['passed'], result
    assert result['landing_xy'] is not None and not result['fell']
    assert result['min_normal_n'] > 0 and not result['joint_violation']
    assert len(scene.controller.balance.records) > 70
    assert all(record['feasible'] for record in scene.controller.balance.records)
    trace = np.loadtxt(tmp_path/'trajectory.csv', delimiter=',', skiprows=1)
    assert np.min(trace[:, 4:6]) > 0 and np.ptp(trace[:, 1]) > .0001


def test_variable_height_lobs_keep_support_and_recover():
    for index in (32, 33):
        seed, pitch = scenario(3, 'validation', index)
        scene = Pitched(pitch, seed, 'mpc')
        result = evaluate(scene, 2.9)
        assert result['passed'] and result['fair'], result
        assert result['first_collision']['geom'] == 'barrel'
        assert result['final_support']['left_contacts'] == result['final_support']['right_contacts'] == 4


def test_curriculum_separates_unseen_speed_tails_and_stops_after_a_fall():
    for i in range(12):
        train, validation, final = [scenario(8, split, i) for split in ('train', 'validation', 'final')]
        assert len({train[0], validation[0], final[0]}) == 3
        assert 1.18 <= train[1].speed <= 1.32
        assert not 1.18 <= final[1].speed <= 1.32
        assert final == scenario(8, 'final', i)
    rows = [dict(passed=i > 0, fell=False, joint_violation=False, torque_violation=False) for i in range(4)]
    assert promoted(rows)
    rows[0]['fell'] = True
    assert not promoted(rows)


def test_declined_pitch_taper_contact_is_not_a_hit_or_free_flight():
    seed, pitch = scenario(8, 'final', 5)
    scene = Pitched(pitch, seed, 'mpc')
    result = evaluate(scene, 1.4)
    assert result['failure'] == 'No swing' and not result['fair']
    assert result['first_collision']['geom'] == 'taper2'
    assert result['contact'] is None
    assert result['ball_rmse_m'] < .03
