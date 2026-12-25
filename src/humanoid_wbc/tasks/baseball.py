"""Headless physics checks for the G1 scene; no tracking or swing controller."""
from dataclasses import asdict

import numpy as np

from ..simulation.baseball import BaseballScene, HEIGHT, Physics
from ..telemetry.files import write_csv, write_json


COLUMNS = ['time_s', 'x_m', 'y_m', 'z_m', 'vx_m_s', 'vy_m_s', 'vz_m_s',
           'wx_body_rad_s', 'wy_body_rad_s', 'wz_body_rad_s', 'pivot_rad', 'pivot_rad_s']


def impact_metrics(scene):
    hits = [event for event in scene.events if event['bat']]
    if len(hits) != 1 or hits[0]['end_s'] is None:
        return dict(passed=False, failure='Expected one completed bat contact', hits=len(hits))
    hit = hits[0]
    velocity = np.array(hit['outgoing_m_s'])
    speed = float(np.linalg.norm(velocity))
    # An ideal pivot cannot add energy. Use the compiled joint-space inertia,
    # including the distance from the pivot to the bat center of mass.
    inertia = scene.pivot_inertia
    energy = .5*inertia*scene.cfg.bat_rate_rad_s**2
    spin = np.linalg.norm(hit['spin_body_rad_s'])
    ball_energy = .5*scene.cfg.ball_mass_kg*(speed**2 + .4*(scene.cfg.ball_radius_m*spin)**2)
    ratio = (ball_energy + .5*inertia*hit['pivot_rad_s']**2)/energy
    passed = (hit['geom'] == 'barrel' and velocity[0] > 0 and 0 < ratio < 1
              and hit['penetration_m'] < .05*scene.cfg.ball_radius_m)
    return dict(passed=bool(passed), hits=1, exit_speed_m_s=speed, kinetic_energy_fraction=float(ratio),
                penetration_m=hit['penetration_m'], contact_s=hit['end_s']-hit['start_s'])


def flight_metrics(scene):
    trace = np.asarray(scene.trace)
    t = trace[:, :1]
    expected = trace[0, 1:4] + t*trace[0, 4:7]
    expected[:, 2] -= .5*scene.cfg.gravity_m_s2*t[:, 0]**2
    error = float(np.linalg.norm(trace[:, 1:4]-expected, axis=1).max())
    if scene.cfg.drag_kg_m or scene.cfg.magnus_kg:
        energy = .5*np.sum(trace[:, 4:7]**2, axis=1)+scene.cfg.gravity_m_s2*trace[:, 3]
        passed = energy[-1] <= energy[0]+1e-8
    else:
        # Semi-implicit Euler has a known vertical bias g*t*dt/2.
        passed = error <= .5*scene.cfg.gravity_m_s2*t[-1, 0]*scene.cfg.timestep_s + 1e-9
    reached_plane = trace[-1, 0] >= scene.pitch_time-1e-10
    return dict(passed=bool(passed and not scene.events and reached_plane), max_vacuum_deviation_m=error)


def run(output, config=None):
    c = Physics.load(config) if config else Physics.load()
    e = BaseballScene(c)
    trials = []
    for mode, seed in [('tee', 42), ('pitch', 42), ('pitch', 43), ('pitch', 44), ('impact', 42)]:
        e.reset(mode, seed)
        duration = e.pitch_time if mode == 'pitch' else .4
        try:
            for _ in range(int(np.ceil(duration*1000))*e.log_stride):
                e.step()
            if mode == 'impact':
                result = impact_metrics(e)
            elif mode == 'pitch':
                result = flight_metrics(e)
            else:
                drift = float(np.max(np.abs(np.asarray(e.trace)[:, 3]-HEIGHT)))
                result = dict(passed=drift < .001 and any(x['geom'] == 'tee_top' for x in e.events),
                              max_height_error_m=drift)
        except RuntimeError as exc:
            result = dict(passed=False, failure=str(exc))
        write_csv(output/f'{mode}_{seed}.csv', COLUMNS, e.trace)
        trials.append(dict(mode=mode, seed=seed, simulated_s=e.data.time, events=e.events, **result))
    report = dict(passed=all(row['passed'] for row in trials), physics=asdict(c), trials=trials)
    write_json(output/'summary.json', report)
    return report
