"""Passive MuJoCo viewer for the same fixed-step trials as the M10 benchmark."""
import queue
import time

import mujoco
import mujoco.viewer
import numpy as np

from ..tasks.motion import MotionExperiment


def _marker(scene, position, radius, color):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3,radius),
                       position, np.eye(3).ravel(), np.array(color,dtype=np.float32))
    scene.ngeom += 1


def draw_motion(scene, e, *, append=False):
    if not append:
        scene.ngeom = 0
    for side, path in e.planner.paths.items():
        for position in path.curve(np.linspace(0,e.planner.duration,24))[:,:3]:
            _marker(scene, position, .0016, (0.,.9,1.,1.))
        _marker(scene, path.curve(e.planner.duration)[:3], .007, (1.,.35,.05,.8))
        _marker(scene, e.data.site(side+'_hand').xpos, .004, (.2,1.,.35,1.))
    balance = e.feedback.core.balance
    _marker(scene, np.r_[balance.cop,.008], .009, (1.,.35,.05,1.))
    _marker(scene, np.r_[e.data.body('pelvis').subtree_com[:2],.008], .008, (.2,1.,.35,1.))


def overlay(e, paused, pushing):
    status = e.failure or e.planner.reason or e.planner.status.value
    core = e.feedback.core
    slip = np.linalg.norm(e.data.site_xpos[core.sites,:2]-e.truth_initial_feet[:,:2],axis=1).max()
    com = e.data.body('pelvis').subtree_com[:2]
    error = np.linalg.norm(com-core.com_reference[:2])
    mode = 'M11' if core.observer is not None else 'M10'
    lines = [f'{mode}  |  {e.scenario}  |  {e.data.time:.2f} s  |  {status}',
             f'CoM error {1000*error:.2f} mm   Foot slip {1000*slip:.2f} mm']
    if core.observer is not None:
        x,y = core.observer.estimate
        lines.append(f'Estimated disturbance XY: {x:+.3f}, {y:+.3f} m/s^2')
    for side, path in e.planner.paths.items():
        position = e.data.site(side+'_hand').xpos
        tracking = np.linalg.norm(position-path.curve(e.planner.elapsed(e.data.time))[:3])
        lines.append(f'{side.title()} tracking {1000*tracking:.2f} mm')
    if pushing:
        lines.append('Torso push: 5 N')
    if paused:
        lines.append('STOPPED - R to restart' if e.failure else 'PAUSED - P to resume')
    return '\n'.join(lines)


def _camera(cam, close, scenario):
    cam.lookat[:] = [0, 0, .77]
    cam.distance = 2.05
    cam.azimuth = 155
    cam.elevation = -12
    if close:
        single = scenario not in ('both','stand')
        cam.lookat[:] = [0, .24 if single else 0, .67]
        cam.distance = .42 if single else 1.


def show_motion(scenario, paused, duration, compensate=False):
    e = MotionExperiment(scenario, compensate=compensate)
    keys = queue.SimpleQueue()
    help_text = ('P pause   R replay   N next scenario   Z zoom   B push\n'
                 'Hands: orange goal / cyan path / green actual\n'
                 'Floor: orange commanded CoP / green CoM')
    print(help_text, flush=True)
    close = False
    push_end = 0
    dt = e.model.opt.timestep
    with mujoco.viewer.launch_passive(e.model,e.data,key_callback=keys.put,
                                     show_left_ui=False,show_right_ui=False) as viewer:
        with viewer.lock():
            _camera(viewer.cam, close, e.scenario)
        start = deadline = time.monotonic()
        while viewer.is_running():
            if duration is not None and time.monotonic()-start >= duration:
                break
            while not keys.empty():
                key = keys.get()
                if key in (ord('N'),ord('R')):
                    if key == ord('N'):
                        e.scenario = e.scenarios[(e.scenarios.index(e.scenario)+1)%len(e.scenarios)]
                    e.reset()
                    push_end = 0
                    paused = False
                elif key == ord('P') and not e.failure:
                    paused = not paused
                elif key == ord('B') and not e.failure:
                    push_end = e.step_count + round(.1/dt)
                elif key == ord('Z'):
                    close = not close
                if key in (ord('N'),ord('Z')):
                    with viewer.lock():
                        _camera(viewer.cam, close, e.scenario)
            if not paused:
                force = e.data.body('torso_link').xfrc_applied
                force[0] = 5. if e.step_count < push_end else 0.
                try:
                    e.step()
                except RuntimeError as exc:
                    e.failure = str(exc)
                    print(f'Motion stopped: {exc}', flush=True)
                    paused = True
                finally:
                    force[0] = 0.
                if e.step_count == round(5./dt):
                    paused = True
            if paused or e.step_count % 10 == 0:
                with viewer.lock():
                    draw_motion(viewer.user_scn,e)
                viewer.set_texts([(None, None, overlay(e,paused,e.step_count < push_end), ''),
                                  (None,mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,help_text,'')])
                viewer.sync()
            deadline += .02 if paused else dt
            time.sleep(max(0,deadline-time.monotonic()))
            if time.monotonic()-deadline > .1:
                deadline = time.monotonic()
