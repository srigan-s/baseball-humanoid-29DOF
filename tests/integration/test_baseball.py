from dataclasses import replace

import numpy as np
import pytest

from humanoid_wbc.simulation.baseball import BaseballScene, LANE_Y, PLATE_X, Physics
from humanoid_wbc.tasks.baseball import flight_metrics, impact_metrics


@pytest.fixture(scope='module')
def scene():
    return BaseballScene(Physics.load())


def advance(e, milliseconds):
    for _ in range(milliseconds*e.log_stride):
        e.step()


def test_pitch_reset_replays_trajectory_and_keeps_robot_independent(scene):
    scene.reset('pitch', 47)
    p, v = scene.ball.qpos[:3].copy(), scene.ball.qvel[:3].copy()
    t = scene.pitch_time
    crossing = p+t*v-[0, 0, .5*scene.cfg.gravity_m_s2*t*t]
    assert crossing[0] == pytest.approx(PLATE_X)
    assert scene.cfg.lateral_m[0] <= crossing[1]-LANE_Y <= scene.cfg.lateral_m[1]
    assert scene.cfg.height_m[0] <= crossing[2] <= scene.cfg.height_m[1]
    duration = int(np.ceil(t*1000))
    advance(scene, duration)
    assert flight_metrics(scene)['passed']
    first = np.array(scene.trace)
    commands = scene.data.ctrl.copy()
    scene.reset('pitch', 48)
    assert not np.allclose(v, scene.ball.qvel[:3])
    advance(scene, duration)
    np.testing.assert_allclose(scene.data.ctrl, commands, atol=1e-8)
    scene.reset('pitch', 47)
    advance(scene, duration)
    np.testing.assert_array_equal(scene.trace, first)


def test_tee_then_passive_collision(scene):
    scene.reset('tee')
    advance(scene, 30)
    assert [event['geom'] for event in scene.events] == ['tee_top']
    np.testing.assert_allclose(scene.ball.qpos[:3], scene.trace[0][1:4], atol=1e-6)
    scene.reset('impact')
    assert not scene.events
    advance(scene, 10)
    assert abs(scene.ball.qvel[0]) < 1e-6
    advance(scene, 20)
    result = impact_metrics(scene)
    assert result['passed'] and result['contact_s'] > scene.cfg.timestep_s
    assert scene.ball.qvel[0] > 5.
    assert abs(scene.pivot.qvel[0]) < .9*scene.cfg.bat_rate_rad_s
    assert scene.robot.metrics()['foot_slip_m'] < .002


def test_refinement_and_mass_distribution(scene):
    fine = BaseballScene(replace(scene.cfg, timestep_s=scene.cfg.timestep_s/2))
    speeds = []
    for e in (scene, fine):
        e.reset('impact')
        advance(e, 30)
        speeds.append(impact_metrics(e)['exit_speed_m_s'])
    assert speeds[0] == pytest.approx(speeds[1], rel=.05)
    bat = fine.model.body('bat')
    assert bat.mass[0] == pytest.approx(fine.cfg.bat_mass_kg)
    assert bat.ipos[1] > .42
    assert np.all(bat.inertia > 0.)


def test_drag_opposes_velocity():
    e = BaseballScene(replace(Physics.load(), drag_kg_m=.001))
    e.reset('pitch')
    advance(e, int(np.ceil(e.pitch_time*1000)))
    assert 0 < -e.ball.qvel[0] < -e.trace[0][4]
    assert flight_metrics(e)['passed']


def test_pitch_spin_reverses_lateral_deflection():
    cfg = replace(Physics.load(), lateral_m=(0., 0.), magnus_kg=.0001)
    for sign in (-1, 1):
        e = BaseballScene(replace(cfg, pitch_spin_rad_s=(0., 0., sign*100.)))
        e.reset('pitch')
        advance(e, int(np.ceil(e.pitch_time*1000)))
        assert sign*e.ball.qvel[1] < 0
        assert flight_metrics(e)['passed']


@pytest.mark.parametrize('change', [dict(speed_m_s=(5, 1)), dict(ball_mass_kg=-1),
                                   dict(drag_kg_m=-.1), dict(timestep_s=.002)])
def test_invalid_physics_rejected(change):
    with pytest.raises(ValueError):
        replace(Physics.load(), **change)
