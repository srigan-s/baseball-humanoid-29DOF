"""Shared measurements for unsupported contact-based batting."""
import numpy as np

from ..simulation.batting import Batting
from ..telemetry.files import write_json


def run(output, config=None):
    scene = Batting(config)
    result = evaluate(scene, 3.3)
    write_json(output/'summary.json', result)
    return result


def evaluate(scene, duration):
    failure = None
    worst = np.zeros(4)
    min_load = np.inf
    try:
        for _ in range(round(duration/scene.model.opt.timestep)):
            scene.step()
            min_load = min(min_load, scene.forces()[:, 0].min())
            if scene.step_count % scene.stride == 0:
                worst = np.maximum(worst, scene.errors())
        scene.check_support()
    except RuntimeError as exc:
        failure = str(exc)
    recovered = (scene.phase == 'READY' and scene.errors()[0] < .005
                 and np.max(abs(scene.data.qvel[scene.v])) < .1)
    if not failure:
        if hasattr(scene, 'plan') and scene.plan is None:
            failure = 'No swing'
        elif scene.exit is None or scene.exit[0] <= 0 or 'SWING' not in scene.phases:
            failure = 'No forward barrel hit'
        elif min_load <= 0 or worst[2] > .005 or worst[3] > .05:
            failure = 'Grasp lost'
        elif not recovered:
            failure = 'Incomplete recovery'
    plan = getattr(scene, 'plan', None)
    return dict(passed=failure is None, failure=failure, phases=scene.phases,
                start_s=plan.start if plan else None,
                timing_error_s=scene.hit['time_s']-plan.contact if scene.hit and plan else None,
                contact=scene.hit, exit_m_s=None if scene.exit is None else scene.exit.tolist(),
                duration_s=scene.data.time, recovered=bool(recovered),
                peak_grip_m=float(worst[2]), peak_grip_rad=float(worst[3]),
                final_support=scene.metrics())
