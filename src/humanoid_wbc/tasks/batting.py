"""Shared measurements for unsupported contact-based batting."""
import numpy as np

from ..simulation.batting import Batting
from ..telemetry.files import write_csv, write_json


def run(output, config=None):
    scene = Batting(config)
    result = evaluate(scene, 3.3, output)
    write_json(output/'summary.json', result)
    return result


def evaluate(scene, duration, output=None):
    failure = None
    worst = np.zeros(4)
    min_load = np.inf
    trace = []
    model, data = scene.model, scene.data
    torque_max = 0.
    previous = data.ctrl.copy()
    slew, effort = [], []
    self_contact = False
    settled = None
    robot_geoms = {i for i, b in enumerate(model.geom_bodyid)
                   if model.body_rootid[b] == model.body('pelvis').id}
    try:
        for _ in range(round(duration/scene.model.opt.timestep)):
            scene.step()
            min_load = min(min_load, scene.forces()[:, 0].min())
            if scene.step_count % scene.stride == 0:
                errors = scene.errors()
                if (scene.hit and scene.phase == 'READY' and errors[0] < .005
                        and np.max(abs(data.qvel[scene.v])) < .1):
                    if settled is None:
                        settled = data.time
                else:
                    settled = None
                worst = np.maximum(worst, errors)
                metrics = scene.metrics()
                torque = data.ctrl/model.actuator_ctrlrange[:, 1]
                torque_max = max(torque_max, np.max(abs(torque)))
                effort.append(np.mean(torque**2))
                slew.append(np.mean(((data.ctrl-previous)/model.actuator_ctrlrange[:, 1])**2))
                previous[:] = data.ctrl
                self_contact |= any(all(g in robot_geoms for g in c.geom) for c in data.contact)
                trace.append([data.time, *data.body('pelvis').subtree_com, metrics['left_load_n'],
                              metrics['right_load_n'], metrics['foot_slip_m'], *errors])
        scene.check_support()
    except RuntimeError as exc:
        failure = str(exc)
    min_load = min(min_load, getattr(scene, 'impact_min_normal', np.inf))
    recovered = settled is not None and data.time-settled >= .10-1e-8
    if not failure:
        if hasattr(scene, 'plan') and scene.plan is None:
            failure = 'No swing'
        elif scene.exit is None or scene.exit[scene.forward_axis] <= 0 or 'SWING' not in scene.phases:
            failure = 'No forward barrel hit'
        elif min_load <= 0 or worst[2] > .005 or worst[3] > .05:
            failure = 'Grasp lost'
        elif not recovered:
            failure = 'Incomplete recovery'
    plan = getattr(scene, 'plan', None)
    if output:
        write_csv(output/'trajectory.csv', ['time_s','com_x','com_y','com_z','left_n','right_n',
                  'slip_m','bat_m','bat_rad','grip_m','grip_rad'], trace)
    fair = scene.landing is not None and 'SWING' in scene.phases and scene.fair_landing()
    estimation = getattr(scene, 'estimation', [])
    times = scene.latency_us
    metrics = scene.metrics()
    return dict(passed=failure is None, failure=failure, phases=scene.phases,
                fair=bool(fair), landing_xy=None if scene.landing is None else scene.landing.tolist(),
                bat_rmse_m=float(np.sqrt(np.mean(np.square(np.asarray(trace)[:, 7])))) if trace else None,
                ball_rmse_m=float(np.sqrt(np.mean(np.sum(np.square(estimation), axis=1)))) if estimation else None,
                peak_slip_m=max((row[6] for row in trace), default=metrics['foot_slip_m']),
                latency_us=np.percentile(times, [50, 95, 99]).tolist() if times else None,
                missed_deadlines=sum(t > 10000 for t in times), ticks=len(times),
                torque_violation=bool(torque_max > 1.), joint_violation=bool(failure and 'limit exceeded' in failure),
                fell=bool(metrics['height_m'] < scene.cfg['fall_height_m'] or metrics['tilt_rad'] > scene.cfg['fall_tilt_rad']),
                effort=float(np.mean(effort)) if effort else None, slew=float(np.mean(slew)) if slew else None,
                self_contact=self_contact, min_normal_n=float(min_load) if trace else None,
                recovery_s=settled-scene.hit['time_s'] if recovered else None,
                start_s=plan.start if plan else None,
                timing_error_s=scene.hit['time_s']-plan.contact if scene.hit and plan else None,
                first_collision=scene.first_collision,
                contact=scene.hit, exit_m_s=None if scene.exit is None else scene.exit.tolist(),
                duration_s=scene.data.time, recovered=bool(recovered),
                peak_grip_m=float(worst[2]), peak_grip_rad=float(worst[3]),
                final_support=metrics)
