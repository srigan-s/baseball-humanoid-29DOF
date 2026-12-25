"""Fixed-foot motion scenarios driven exclusively by controller estimates."""
from time import perf_counter

import numpy as np

from ..control.balance import BalancePlanner
from ..control.motion import MotionPlanner, Pose, Status, TaskGoal, hand_pose
from ..estimation.so3 import exp, log
from ..kinematics.jacobian import site_jacobian
from ..simulation.estimated import EstimatedExperiment
from ..telemetry.files import write_json


def run_motion(scenario, seed=42):
    if scenario not in ('static', 'moving', 'both', 'unreachable', 'cancel'):
        raise ValueError('Unknown motion scenario')
    e = EstimatedExperiment(seed=seed)
    controller = e.feedback
    core = controller.core
    core.balance = BalancePlanner('mpc', core.com_reference)
    planner = MotionPlanner(controller.model)
    core.motion = planner
    left, right = (hand_pose(controller.data, side) for side in ('left','right'))
    relative = Pose(left.rotation.T@(right.position-left.position), left.rotation.T@right.rotation)
    planning_ms, errors = [], []
    saturated = 0
    slip = 0.
    fell = False
    failure = None
    targets = {}
    relative_errors = []
    try:
        for tick in range(2500):
            if tick == 250 or (scenario == 'moving' and tick in (500,750,1000)):
                phase = (tick-250)/750
                offset = np.array([.025, 0., .012])
                if scenario == 'moving':
                    offset += [.008*np.sin(np.pi*phase), .01*phase, .004*phase]
                if scenario == 'unreachable':
                    offset[0] = 2.
                target = Pose(left.position+offset, exp([0.,.02,0.])@left.rotation)
                goal = (TaskGoal('both', target, right_in_left=relative) if scenario == 'both'
                        else TaskGoal('left', target))
                start = perf_counter()
                accepted = planner.plan(controller.data, goal)
                planning_ms.append(1000*(perf_counter()-start))
                if not accepted:
                    failure = planner.reason
                    break
                targets = goal.targets()
            if scenario == 'cancel' and tick == 750:
                start = perf_counter()
                planner.cancel(controller.data)
                planning_ms.append(1000*(perf_counter()-start))
            e.step()
            d, m = e.data, e.model
            slip = max(slip, float(np.linalg.norm(d.site_xpos[core.sites,:2] -
                                                  e.truth_initial_feet[:,:2], axis=1).max()))
            saturated += int(np.any((d.ctrl <= m.actuator_ctrlrange[:,0]+1e-6) |
                                    (d.ctrl >= m.actuator_ctrlrange[:,1]-1e-6)))
            if d.qpos[2] < .55 or d.body('pelvis').xmat[8] < np.cos(.5):
                fell = True
                failure = 'Observed fall threshold'
                break
            if tick%5 == 0:
                if scenario == 'both' and planner.points:
                    a, b = (hand_pose(d, side) for side in ('left','right'))
                    relative_errors.append([np.linalg.norm(a.rotation.T@(b.position-a.position)-relative.position),
                                            np.linalg.norm(log(relative.rotation@b.rotation.T@a.rotation))])
                for side, path in planner.paths.items():
                    # The plant has advanced one physics step past the command.
                    point = path.sample(planner.elapsed(d.time), d.time)
                    pose = hand_pose(d, side)
                    twist = site_jacobian(m,d,side+'_hand')@d.qvel
                    errors.append([np.linalg.norm(pose.position-point.pose.position),
                                   np.linalg.norm(log(point.pose.rotation@pose.rotation.T)),
                                   np.linalg.norm(twist[:3]-point.velocity[:3]),
                                   np.linalg.norm(twist[3:]-point.velocity[3:])])
    except RuntimeError as exc:
        failure = str(exc)
    final = {}
    for side, target in targets.items():
        actual = hand_pose(e.data, side)
        final[side] = dict(position_m=float(np.linalg.norm(actual.position-target.position)),
                           angle_rad=float(np.linalg.norm(log(target.rotation@actual.rotation.T))))
    completed = (failure is None and planner.status == Status.SUCCEEDED and slip < .02
                 and all(r['position_m'] <= goal.tolerance_m and r['angle_rad'] <= goal.tolerance_rad
                         for r in final.values()))
    if not completed and not failure and planner.status != Status.CANCELLED:
        failure = planner.reason or 'Motion did not meet final acceptance limits'
    return dict(scenario=scenario, seed=seed, status=planner.status.value, completed=completed,
                failure=failure or planner.reason or None, planning_ms=planning_ms, final=final,
                peak_relative_error_m_rad=np.max(relative_errors,axis=0).tolist() if relative_errors else None,
                tracking_rmse_m_rad_m_s_rad_s=np.sqrt(np.mean(np.square(errors),axis=0)).tolist() if errors else None,
                min_modeled_clearance_m=planner.min_clearance if np.isfinite(planner.min_clearance) else None,
                max_slip_m=slip, saturated_ticks=saturated, observed_fall=fell, simulated_s=float(e.data.time))


def benchmark(output, seeds, seed_start):
    if seeds < 1:
        raise ValueError('Positive seed count required')
    trials = [run_motion(name, seed) for name in ('static','moving','both','unreachable','cancel')
              for seed in range(seed_start, seed_start+seeds)]
    report = dict(trials=trials, completion_rate={
        name: sum(t['completed'] for t in trials if t['scenario'] == name)/seeds
        for name in ('static','moving','both')})
    write_json(output/'summary.json', report)
    return report
