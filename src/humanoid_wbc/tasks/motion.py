"""Fixed-foot motion scenarios driven exclusively by controller estimates."""
from time import perf_counter

import numpy as np

from ..control.balance import BalancePlanner
from ..control.disturbance import DisturbanceObserver
from ..control.motion import MotionPlanner, Pose, Status, TaskGoal, hand_pose
from ..estimation.so3 import exp, log
from ..kinematics.jacobian import site_jacobian
from ..simulation.estimated import EstimatedExperiment
from ..telemetry.files import write_json


class MotionExperiment(EstimatedExperiment):
    scenarios = ('both', 'static', 'moving', 'cancel', 'stand', 'unreachable')

    def __init__(self, scenario, seed=42, *, compensate=False, backend='python'):
        if scenario not in self.scenarios:
            raise ValueError('Unknown motion scenario')
        self.scenario = scenario
        self.compensate = compensate
        super().__init__(seed=seed,backend=backend)

    def reset(self):
        super().reset()
        core = self.feedback.core
        core.balance = BalancePlanner('mpc', core.com_reference)
        if self.backend == 'cpp':
            from ..control.cpp_backend import CppBackend
            core.native_task = CppBackend()
        if self.compensate:
            core.observer = DisturbanceObserver()
        self.planner = MotionPlanner(self.feedback.model)
        core.motion = self.planner
        left, right = (hand_pose(self.feedback.data, side) for side in ('left','right'))
        self.left = left
        self.relative = Pose(left.rotation.T@(right.position-left.position), left.rotation.T@right.rotation)
        self.planning_ms = []
        self.targets = {}

    def _submit(self, goal):
        start = perf_counter()
        if goal is None:
            self.planner.cancel(self.feedback.data)
        elif not self.planner.plan(self.feedback.data, goal):
            self.planning_ms.append(1000*(perf_counter()-start))
            self.failure = self.planner.reason
            raise RuntimeError(self.failure)
        self.planning_ms.append(1000*(perf_counter()-start))
        if goal is not None:
            self.targets = goal.targets()

    def step(self):
        tick = self.step_count
        if self.scenario != 'stand' and (tick == 250 or (self.scenario == 'moving' and tick in (500,750,1000))):
            phase = (tick-250)/750
            offset = np.array([.025, 0., .012])
            if self.scenario == 'moving':
                offset += [.008*np.sin(np.pi*phase), .01*phase, .004*phase]
            if self.scenario == 'unreachable':
                offset[0] = 2.
            target = Pose(self.left.position+offset, exp([0.,.02,0.])@self.left.rotation)
            self.goal = (TaskGoal('both', target, right_in_left=self.relative) if self.scenario == 'both'
                         else TaskGoal('left', target))
            self._submit(self.goal)
        if self.scenario == 'cancel' and tick == 750:
            self._submit(None)
        super().step()


def run_motion(scenario, seed=42):
    e = MotionExperiment(scenario, seed)
    core, planner, relative = e.feedback.core, e.planner, e.relative
    errors = []
    saturated = 0
    slip = 0.
    fell = False
    failure = None
    relative_errors = []
    try:
        for tick in range(2500):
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
    for side, target in e.targets.items():
        actual = hand_pose(e.data, side)
        final[side] = dict(position_m=float(np.linalg.norm(actual.position-target.position)),
                           angle_rad=float(np.linalg.norm(log(target.rotation@actual.rotation.T))))
    completed = (failure is None and planner.status == Status.SUCCEEDED and slip < .02
                 and all(r['position_m'] <= e.goal.tolerance_m and r['angle_rad'] <= e.goal.tolerance_rad
                         for r in final.values()))
    if not completed and not failure and planner.status != Status.CANCELLED:
        failure = planner.reason or 'Motion did not meet final acceptance limits'
    return dict(scenario=scenario, seed=seed, status=planner.status.value, completed=completed,
                failure=failure or planner.reason or None, planning_ms=e.planning_ms, final=final,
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
