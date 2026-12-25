import numpy as np

from humanoid_wbc.simulation.batting import Batting, Pitch, Pitched, PLATE
from humanoid_wbc.tasks.batting import evaluate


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
