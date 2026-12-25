"""Paired M16 observations and forecasts on unmodified M15 MuJoCo pitches."""
from time import perf_counter_ns

import numpy as np

from ..estimation.ball import BallFilter, crossing
from ..simulation.ball_sensor import BallSensor
from ..simulation.baseball import BaseballScene, Physics, PLATE_X
from ..telemetry.files import write_json


FORECAST_MS = 100


def pitch(scene, seed):
    scene.reset('pitch', seed)
    while scene.ball.qpos[0] > PLATE_X:
        if scene.data.time >= .6 or scene.events:
            raise RuntimeError(f'Pitch {seed} left the free-flight envelope')
        scene.step()
    if scene.events:
        raise RuntimeError(f'Unexpected pre-plate contact on pitch {seed}')
    # Ground truth is interpolated only for scoring, never passed to a tracker.
    a = np.array(scene.trace[-1][:4])
    if a[1] <= PLATE_X:
        a = np.array(scene.trace[-2][:4])
    b = np.r_[scene.data.time, scene.ball.qpos[:3]]
    hit = a+(b-a)*((PLATE_X-a[1])/(b[1]-a[1]))
    return np.asarray(scene.trace)[::BallSensor.period_ms, :7], hit


def evaluate(frames, truth, hit, method, camera, gravity):
    raw = method == 'raw'
    tracker = BallFilter(gravity=0. if method == 'cv' else gravity)
    observations = []
    errors, times = [], []
    forecast = None
    sigma = None
    for obs, row in zip(frames, truth, strict=True):
        if obs.value is not None:
            observations.append(obs)
        if not raw:
            tracker.observe(obs.time, obs.value, obs.sigma, camera)
        if len(observations) < 2:
            continue
        if raw:
            prev, last = observations[-2:]
            vel = (last.value-prev.value)/(last.time-prev.time)
            state = np.r_[last.value, vel]
        else:
            state = tracker.state
        errors.append(state-row[1:7])
        start = perf_counter_ns()
        if raw:
            prediction = crossing(last.time, state, PLATE_X, 0.)
        else:
            estimate = tracker.intercept(PLATE_X)
            prediction = (estimate.time, estimate.position) if estimate else None
        times.append((perf_counter_ns()-start)/1000)
        if round(obs.time*1000) == FORECAST_MS and prediction and prediction[0] > obs.time:
            forecast = np.r_[prediction[0], prediction[1][1:]]
            if not raw:
                sigma = np.sqrt(estimate.covariance.diagonal()).tolist()
    if not errors:
        raise RuntimeError('Insufficient observations for tracking evaluation')
    squared = np.mean(np.square(errors), axis=0)
    result = dict(method=method, samples=len(errors), position_rmse_m=float(np.sqrt(sum(squared[:3]))),
                  velocity_rmse_m_s=float(np.sqrt(sum(squared[3:]))),
                  dropped=sum(o.value is None for o in frames), rejected=None if raw else tracker.rejected,
                  accepted=None if raw else tracker.accepted,
                  crossing_error_s_y_m_z_m=None, crossing_sigma_s_y_m_z_m=sigma)
    if forecast is not None:
        result['crossing_error_s_y_m_z_m'] = (forecast-hit[[0, 2, 3]]).tolist()
    return result, times


def benchmark(output, seeds, seed_start):
    if seeds < 1 or seed_start < 0:
        raise ValueError('Expected a positive pitch count and nonnegative seed')
    scene = BaseballScene(Physics.load())
    rows, timings = [], {}
    for seed in range(seed_start, seed_start+seeds):
        truth, hit = pitch(scene, seed)
        for regime in ('nominal', 'degraded'):
            for stereo in (False, True):
                sensor = BallSensor(seed, stereo=stereo, degraded=regime == 'degraded')
                frames = [sensor.sample(t, pos) for t, *pos in truth[:, :4]]
                for method in (('stereo_ekf',) if stereo else ('raw', 'cv', 'ballistic_kf')):
                    row, times = evaluate(frames, truth, hit, method, sensor.camera, scene.cfg.gravity_m_s2)
                    rows.append(dict(seed=seed, regime=regime, **row))
                    timings.setdefault((regime, method), []).extend(times)
    summary = []
    for (regime, method), times in timings.items():
        group = [r for r in rows if r['regime'] == regime and r['method'] == method]
        valid = [r for r in group if r['crossing_error_s_y_m_z_m'] is not None]
        result = dict(regime=regime, method=method, trials=seeds, forecasts=len(valid),
                      accepted=sum(r['accepted'] for r in group) if method != 'raw' else None,
                      rejected=sum(r['rejected'] for r in group) if method != 'raw' else None,
                      drops=sum(r['dropped'] for r in group),
                      prediction_us_p50_p95_p99=np.percentile(times, [50, 95, 99]).tolist())
        for key in ('position_rmse_m', 'velocity_rmse_m_s'):
            result[key] = float(np.sqrt(np.mean([r[key]**2 for r in group])))
        if valid:
            err = np.array([r['crossing_error_s_y_m_z_m'] for r in valid])
            result['time_rmse_s'] = float(np.sqrt(np.mean(err[:, 0]**2)))
            result['plate_rmse_m'] = float(np.sqrt(np.mean(np.sum(err[:, 1:]**2, axis=1))))
            if method != 'raw':
                sigma = np.array([r['crossing_sigma_s_y_m_z_m'] for r in valid])
                result['within_2sigma_t_y_z'] = np.sum(abs(err) <= 2*sigma, axis=0).tolist()
        summary.append(result)
    report = dict(seed_start=seed_start, seeds=seeds, forecast_ms=FORECAST_MS,
                  period_ms=BallSensor.period_ms, summary=summary)
    write_json(output/'trials.json', dict(trials=rows))
    write_json(output/'summary.json', report)
    return report
