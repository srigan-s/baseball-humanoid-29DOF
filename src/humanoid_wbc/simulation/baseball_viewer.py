"""Slow-motion physics lab: free ball, pivoted bat and independently standing G1."""
import queue
import time

import mujoco
import mujoco.viewer
import numpy as np

from .baseball import BaseballScene, LANE_Y, Physics, PLATE_X


def draw_trail(scene, trace):
    scene.ngeom = 0
    for row in trace[-120::3]:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.full(3, .008), np.array(row[1:4]), np.eye(3).ravel(),
                           np.array([.15, .85, 1., .8], dtype=np.float32))
        scene.ngeom += 1


def show_baseball(config, paused, duration):
    e = BaseballScene(Physics.load(config) if config else Physics.load())
    e.reset('impact')
    keys = queue.SimpleQueue()
    close = False
    help_text = 'P pause   R replay   N next mode   L new pitch   Z zoom'
    print('M15 pivot fixture (not a robot swing):', help_text, flush=True)
    with mujoco.viewer.launch_passive(e.model, e.data, key_callback=keys.put,
                                     show_left_ui=False, show_right_ui=False) as viewer:
        start = time.monotonic()
        while viewer.is_running():
            frame = time.monotonic()
            if duration is not None and frame-start >= duration:
                break
            while not keys.empty():
                key = keys.get()
                if key in (ord('R'), ord('N'), ord('L')):
                    if key == ord('N'):
                        e.reset(e.modes[(e.modes.index(e.mode)+1) % len(e.modes)], e.seed)
                    elif key == ord('L'):
                        e.reset('pitch', e.seed+1)
                    else:
                        e.reset(e.mode, e.seed)
                    paused = False
                elif key == ord('P'):
                    paused = not paused
                elif key == ord('Z'):
                    close = not close
                    set_camera(viewer, close)
            if not e.tick:
                set_camera(viewer, close)
            stop = e.pitch_time if e.mode == 'pitch' else .4
            if e.data.time >= stop-1e-10:
                paused = True
            if not paused:
                # Slow the contact window further, without changing physics dt.
                frames = 1 if e.mode == 'impact' and e.data.time < .04 else 4
                for _ in range(frames*e.log_stride):
                    e.step()
                    if e.data.time >= stop-1e-10:
                        paused = True
                        break
            with viewer.lock():
                draw_trail(viewer.user_scn, e.trace)
            hit = any(x['bat'] for x in e.events)
            label = (f'M15 | {e.mode} | seed {e.seed} | {e.data.time:.3f} s\n'
                     f'Ball {np.linalg.norm(e.ball.qvel[:3]):.2f} m/s   '
                     f'Fixture contact: {"yes" if hit else "no"}\n'
                     'Independent pivot fixture - G1 standing only')
            viewer.set_texts([(None, None, label, ''),
                              (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, help_text, '')])
            viewer.sync()
            time.sleep(max(0., .02-(time.monotonic()-frame)))


def set_camera(viewer, close):
    with viewer.lock():
        viewer.cam.azimuth = 62
        viewer.cam.elevation = -29
        viewer.cam.lookat[:] = [PLATE_X, LANE_Y, .9] if close else [1.8, LANE_Y, .7]
        viewer.cam.distance = 1.1 if close else 4.8
