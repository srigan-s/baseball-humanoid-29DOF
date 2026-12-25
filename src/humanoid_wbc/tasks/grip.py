"""Score the full unsupported ready, reposition, hold and return sequence."""
import numpy as np

from ..control.grip import READY
from ..simulation.grip import GripExperiment
from ..telemetry.files import write_csv, write_json


def run(output, config=None):
    experiment = GripExperiment(config)
    m, d = experiment.model, experiment.data
    motion = experiment.controller.motion
    columns = ['time_s', 'bat_error_m', 'bat_error_rad', 'grip_error_m', 'grip_error_rad',
               'arm_speed_rad_s', 'joint_margin_rad', 'foot_slip_m', 'torque_fraction',
               'hand_spacing_m', 'bat_displacement_m', 'left_normal_n', 'left_up_n',
               'right_normal_n', 'right_up_n']
    rows = []
    failure = None
    try:
        for _ in range(round(6./m.opt.timestep)):
            experiment.step()
            q = d.qpos[experiment.q[motion.q]]
            margin = min(np.min(q-motion.lower), np.min(motion.upper-q))
            rows.append([d.time, *experiment.errors(), np.max(abs(d.qvel[experiment.v[motion.v]])), margin,
                         experiment.metrics()['foot_slip_m'], np.max(abs(d.ctrl)/m.actuator_ctrlrange[:, 1]),
                         np.linalg.norm(d.site('left_hand').xpos-d.site('right_hand').xpos),
                         np.linalg.norm(d.body('bat').xpos-READY.position), *experiment.forces().ravel()])
        experiment.check_support()
    except RuntimeError as exc:
        failure = str(exc)
    report = dict(duration_s=d.time, bat_mass_kg=float(m.body('bat').mass[0]), samples=len(rows))
    if rows:
        values = np.asarray(rows)
        peaks = dict(zip(columns[1:], values[:, 1:].max(axis=0).tolist(), strict=True))
        for name in ('joint_margin_rad', 'hand_spacing_m', 'left_normal_n', 'right_normal_n'):
            report['min_'+name] = float(values[:, columns.index(name)].min())
        for side in ('left', 'right'):
            report[f'mean_{side}_up_n'] = float(values[:, columns.index(f'{side}_up_n')].mean())
            if failure is None and (report[f'min_{side}_normal_n'] <= 0 or report[f'mean_{side}_up_n'] <= 0):
                failure = f'{side} hand lost contact or did not support the bat'
        peaks.pop('joint_margin_rad')
        report['peak'] = peaks
        report['final_bat_error_m'] = float(rows[-1][1])
        limits = dict(bat_error_m=.005, bat_error_rad=.05, grip_error_m=.005,
                      grip_error_rad=.05, foot_slip_m=experiment.cfg['max_foot_slip_m'],
                      torque_fraction=1.)
        for name, limit in limits.items():
            if failure is None and peaks[name] > limit:
                failure = f'{name} exceeded {limit}'
    report.update(passed=failure is None, failure=failure)
    write_csv(output/'grip.csv', columns, rows)
    write_json(output/'summary.json', report)
    return report
