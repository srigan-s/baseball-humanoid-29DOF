import numpy as np

from humanoid_wbc.simulation.batting import Batting, Pitch, Pitched, PLATE
from humanoid_wbc.simulation.at_bat import AtBat
from humanoid_wbc.tasks.batting import evaluate
from humanoid_wbc.tasks.curriculum import scenario, promoted


def test_cross_plate_swing_returns_machine_pitch_and_resets():
    scene = AtBat()
    loaded = scene.ball.qpos.copy()
    for _ in range(800):
        scene.step()
    np.testing.assert_allclose(scene.ball.qpos, loaded, atol=1e-9)
    result = evaluate(scene, 2.7)
    assert result['passed'] and result['fair'] and not result['self_contact'], result
    assert result['first_collision']['geom'] == 'barrel'
    assert result['contact']['velocity_m_s'][1] > .3 and scene.exit[1] > 0
    assert not scene.ball_force.any()
    scene.reset()
    assert not scene.released and scene.hit is None
    np.testing.assert_allclose(scene.ball.qpos, loaded)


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
