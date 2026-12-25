"""Local paired-pose screening and unsupported, unloaded tracking diagnostics."""
from itertools import product
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from humanoid_wbc.control.motion import MotionPlanner, Pose, TaskGoal, hand_pose
from humanoid_wbc.estimation.so3 import exp, log
from humanoid_wbc.kinematics.jacobian import site_jacobian
from humanoid_wbc.tasks.motion import MotionExperiment
from humanoid_wbc.telemetry.files import write_json


def goal(e, x, z, pitch, duration):
    target = Pose(e.left.position + [x, 0., z], exp([0., pitch, 0.]) @ e.left.rotation)
    return TaskGoal('both', target, duration, right_in_left=e.relative)


def screen(e):
    rows = []
    for x, z, pitch in product((-.05, .025, .10, .20), (-.05, .012, .08), (-.1, .02, .1)):
        planner = MotionPlanner(e.feedback.model)
        request = goal(e, x, z, pitch, 2.)
        start = perf_counter()
        accepted = planner.plan(e.feedback.data, request)
        rows.append(dict(x_z_pitch=[x, z, pitch], accepted=accepted, reason=planner.reason,
                         planning_ms=1000*(perf_counter()-start),
                         duration_s=planner.duration if accepted else None,
                         clearance_m=planner.min_clearance if accepted else None))
    return rows


def measure(e):
    d, m, core = e.data, e.model, e.feedback.core
    hands = [hand_pose(d, side) for side in ('left', 'right')]
    left, right = hands
    relative = [np.linalg.norm(left.rotation.T @ (right.position-left.position)-e.relative.position),
                np.linalg.norm(log(e.relative.rotation @ right.rotation.T @ left.rotation))]
    errors, speeds = [], []
    for (side, path), actual in zip(e.planner.paths.items(), hands, strict=True):
        target = path.sample(e.planner.elapsed(d.time), d.time)
        errors.append([np.linalg.norm(actual.position-target.pose.position),
                       np.linalg.norm(log(target.pose.rotation @ actual.rotation.T))])
        twist = site_jacobian(m, d, side+'_hand') @ d.qvel
        speeds.append([np.linalg.norm(twist[:3]), np.linalg.norm(twist[3:])])
    loads = np.zeros(2)
    for i, contact in enumerate(d.contact):
        if e.sensors.floor in contact.geom:
            other = sum(contact.geom)-e.sensors.floor
            if other in e.sensors.geoms:
                force = np.empty(6)
                mujoco.mj_contactForce(m, d, i, force)
                loads[e.sensors.geoms[other]//4] += force[0]
    mujoco.mj_subtreeVel(m, d)
    pelvis = m.body('pelvis').id
    com = np.linalg.norm(d.subtree_com[pelvis, :2]-core.com_reference[:2])
    speed = np.linalg.norm(d.subtree_linvel[pelvis, :2])
    slip = np.linalg.norm(d.site_xpos[core.sites, :2]-e.truth_initial_feet[:, :2], axis=1).max()
    tilt = np.arccos(np.clip(d.xmat[pelvis, 8], -1., 1.))
    return errors, relative, speeds, loads, [com, speed, slip, tilt]


def run(seed, duration, offset=(.025, .012, .02)):
    e = MotionExperiment('stand', seed)
    core, d, m = e.feedback.core, e.data, e.model
    ids = m.actuator_trnid[:, 0]
    samples, peaks = [], []
    result = dict(seed=seed, requested_s=duration, x_z_pitch=offset, failure=None)
    try:
        for tick in range(2500):
            if tick == 250:
                e._submit(goal(e, *offset, duration))
                result.update(retimed_s=e.planner.duration, planning_ms=e.planning_ms[0])
            e.step()
            if tick < 250:
                continue
            q = d.qpos[e.feedback.qids]
            violation = max(0., max(m.jnt_range[ids, 0]-q), max(q-m.jnt_range[ids, 1]))
            peaks.append([max(abs(d.qvel[e.feedback.vids])), max(abs(d.qacc[e.feedback.vids])),
                          max(abs(d.actuator_force)/m.actuator_ctrlrange[:, 1]), violation, core.residual])
            if (tick+1) % 5 == 0:
                samples.append(measure(e))
            if d.qpos[2] < .55 or d.xmat[m.body('pelvis').id, 8] < np.cos(.5):
                raise RuntimeError('Observed fall threshold')
    except RuntimeError as exc:
        result['failure'] = str(exc)
    result.update(status=e.planner.status.value, reason=e.planner.reason, simulated_s=float(d.time))
    if peaks:
        result['peak_joint_rate_accel_torque_fraction_range_violation_qp_residual'] = np.max(peaks, axis=0).tolist()
    if samples:
        errors, relative, speeds, loads, balance = map(np.asarray, zip(*samples))
        result.update(hand_rmse_m_rad=np.sqrt(np.mean(errors**2, axis=0)).tolist(),
                      final_m_rad=errors[-1].tolist(),
                      peak_relative_m_rad=relative.max(axis=0).tolist(),
                      peak_hand_m_s_rad_s=speeds.max(axis=(0, 1)).tolist(),
                      min_load_n=loads.min(axis=0).tolist(),
                      peak_com_speed_slip_tilt=balance.max(axis=0).tolist(),
                      settled_last_half_second=bool(len(balance) >= 50 and not result['failure']
                                                    and np.all(balance[-50:, :2] <= [.005, .01])))
    return result


if __name__ == '__main__':
    experiment = MotionExperiment('stand', 700)
    for _ in range(250):
        experiment.step()
    model = experiment.model
    joints = {model.joint(j).name: [*model.jnt_range[j], *model.actuator_ctrlrange[i]]
              for i, j in enumerate(model.actuator_trnid[:, 0])}
    report = dict(joint_rad_nm=joints, right_in_left_m=experiment.relative.position.tolist(),
                  grid=screen(experiment), trials=[run(s, t) for s, t in product((700, 701), (2., 1., .5, .25))],
                  additional=[run(700, 2., offset) for offset in [(-.05, .012, .1), (.10, .012, .02)]])
    write_json(Path('artifacts/audit/paired.json'), report)
