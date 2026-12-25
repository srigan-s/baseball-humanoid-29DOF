"""Live MuJoCo physics viewer. On macOS run this module with mjpython."""
import argparse
from pathlib import Path
import queue
import time
import mujoco
import mujoco.viewer
import numpy as np
from .live import LiveExperiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["smoke", "fixed-base-reach", "joint-pd", "stand", "reach", "motion", "baseball", "grip", "tee", "batting", "at-bat"], default="fixed-base-reach")
    parser.add_argument("--scenario", choices=["both","static","moving","cancel","stand","unreachable"])
    parser.add_argument("--observer", action="store_true", help="Enable M11 compensation in motion mode")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--regulation-ball", action="store_true",
                        help="At-bat only: stress the grip with a 145 g baseball instead of a 20 g practice ball")
    parser.add_argument("--validation-level", type=int, choices=range(2, 9),
                        help="Replay curriculum validation pitch 0..3 selected by --trial")
    parser.add_argument("--aim", action="store_true",
                        help="Replay compact aim study pitch --trial (0-based), fixed center unless --checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Trusted local batting PPO .zip (requires batting extra)")
    parser.add_argument("--gravity-compensation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--estimator", choices=["oracle","imu","eskf"], default="oracle")
    parser.add_argument("--estimator-backend", choices=["python","cpp"], default="python")
    parser.add_argument("--start-paused", action="store_true", help="Press P when ready to start physics")
    parser.add_argument("--duration", type=float, help="Auto-close after this many wall-clock seconds (optional)")
    args = parser.parse_args()
    if args.regulation_ball and args.task != "at-bat":
        parser.error("--regulation-ball requires --task at-bat")
    if args.task != "batting" and (args.validation_level or args.checkpoint or args.aim):
        parser.error("--validation-level, --checkpoint and --aim require --task batting")
    if args.aim and args.validation_level:
        parser.error("--aim uses the held-out bank, not --validation-level")
    policy = None
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("duration must be positive and finite")
    if args.task == "baseball":
        if args.scenario or args.observer or args.trial or args.estimator != "oracle" or args.estimator_backend != "python":
            parser.error("Baseball uses the standalone M15 fixture and oracle standing controller")
        from .baseball_viewer import show_baseball
        show_baseball(args.config, args.start_paused, args.duration)
        return
    if args.task == "motion":
        if args.config or args.trial or args.estimator == "imu" or args.estimator_backend != "python":
            parser.error("Motion uses the benchmark's Python ESKF and standard configuration")
        from .motion_viewer import show_motion
        show_motion(args.scenario or "both", args.start_paused, args.duration, args.observer)
        return
    if args.scenario or args.observer:
        parser.error("--scenario and --observer require --task motion")
    if args.estimator != "oracle":
        if args.task not in ("stand", "reach"):
            parser.error("Estimated feedback supports stand/reach only")
        from .estimated import EstimatedExperiment,estimator_config
        experiment = EstimatedExperiment(args.estimator,args.task,config=estimator_config(args.config),trial=args.trial,backend=args.estimator_backend)
    elif args.task == "at-bat":
        if args.config or args.trial < 0 or args.estimator_backend != "python":
            parser.error("At-bat uses a nonnegative camera seed and the standard Python controller")
        from .at_bat import AtBat, SPEED
        experiment = AtBat(args.trial, regulation_ball=args.regulation_ball)
        profile = '145 g stress test' if args.regulation_ball else '20 g practice ball'
        pitch_label = f'60 ft | {SPEED:.2f} m/s | {profile}'
        print(f"At-bat: {pitch_label}. Z overhead, L full lane, R reset.")
    elif args.task == "batting":
        if args.config or args.estimator_backend != "python":
            parser.error("Batting uses standard slow pitches and Python MPC")
        from .batting import Pitched, Pitch
        seed, pitch = args.trial, Pitch(1.25)
        if args.validation_level:
            from ..tasks.curriculum import scenario
            if args.trial not in range(4):
                parser.error("Curriculum validation requires --trial 0..3")
            seed, pitch = scenario(args.validation_level, 'validation', 10*args.validation_level+args.trial)
        if args.checkpoint or args.aim:
            if args.checkpoint and not args.checkpoint.is_file():
                parser.error(f"Missing batting checkpoint: {args.checkpoint}")
            try:
                from stable_baselines3 import PPO
                from ..tasks.batting_aim import replay
            except ModuleNotFoundError as exc:
                parser.error(f"{exc}. Run with uv run --extra batting")
            if args.checkpoint:
                policy = PPO.load(args.checkpoint, device='cpu')
        if args.aim:
            try:
                experiment = replay(args.trial, policy)
            except ValueError as exc:
                parser.error(str(exc))
            print(f"Pitch seed {experiment.seed}, compact MPC: {'PPO aim' if policy else 'center'}")
        else:
            experiment = Pitched(pitch, seed, 'learned' if policy is not None else 'mpc')
            if policy is not None:
                from ..tasks.batting_rl import apply_policy
                apply_policy(policy, experiment)
            print(f"Pitch seed {seed}, controller: {experiment.mode}")
    elif args.task in ("grip", "tee"):
        if args.trial or args.estimator_backend != "python":
            parser.error("Grip uses the Python oracle controller and one pose sequence")
        from .grip import GripExperiment
        from .batting import Batting
        experiment = GripExperiment(args.config) if args.task == "grip" else Batting(args.config)
    elif args.task == "reach":
        from .reaching import ReachingExperiment
        experiment = ReachingExperiment(args.trial)
    elif args.task == "stand":
        from .standing import StandingExperiment
        experiment = StandingExperiment(args.config)
    else:
        experiment = LiveExperiment(args.task, args.trial, args.gravity_compensation, args.config)
    keys = queue.SimpleQueue()
    print(f"Live {args.task}: R resets; P pauses/resumes; close window to quit.")
    print("Standing: free pelvis, joint torques only; contact loss stops the demo." if args.task in ("stand", "reach", "grip", "tee", "batting", "at-bat") else "Pelvis/waist/legs are welded in M1/M2.")
    with mujoco.viewer.launch_passive(experiment.model, experiment.data, key_callback=keys.put) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, 0, 0.8]
            viewer.cam.distance = 2.0
            viewer.cam.azimuth = 145
            viewer.cam.elevation = -15
            if args.task in ("grip", "tee"):
                viewer.cam.lookat[:] = [.12, 0., .88]
                viewer.cam.distance = 2.55
                viewer.cam.azimuth = 105 if args.task == "tee" else 135
            if args.task == "batting":
                viewer.cam.lookat[:] = [.58, 0., 1.32]
                viewer.cam.distance = 4.
                viewer.cam.azimuth = 95
            if args.task == "at-bat":
                set_at_bat_camera(viewer.cam)
            if experiment.target is not None:
                mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                                   np.array([.015, .015, .015]), experiment.target,
                                   np.eye(3).ravel(), np.array([1., .15, .1, .8], dtype=np.float32))
                viewer.user_scn.ngeom = 1
        start = time.monotonic()
        deadline = start
        paused = args.start_paused
        close = False
        at_bat_view = 'field'
        while viewer.is_running():
            if args.duration is not None and time.monotonic() - start >= args.duration:
                break
            while not keys.empty():
                key = keys.get()
                if key == 82:  # GLFW R
                    if args.task == "at-bat" and experiment.failure:
                        paused = False
                    experiment.reset()
                    if policy is not None and not args.aim:
                        apply_policy(policy, experiment)
                elif key == 80:  # GLFW P
                    if args.task != "at-bat" or not experiment.failure:
                        paused = not paused
                elif args.task == "at-bat" and key in (ord('Z'), ord('L')):
                    view = 'lane' if key == ord('L') else 'overhead'
                    at_bat_view = 'field' if view == at_bat_view else view
                    with viewer.lock():
                        set_at_bat_camera(viewer.cam, at_bat_view)
                elif args.task == "grip" and key == ord('G'):
                    experiment.set_open(True)
                elif args.task == "grip" and key == ord('Z'):
                    close = not close
                    with viewer.lock():
                        viewer.cam.lookat[:] = [.34, 0., 1.02] if close else [.12, 0., .88]
                        viewer.cam.distance = .75 if close else 2.55
            if not paused:
                if args.task == "at-bat" and experiment.data.time >= experiment.replay_time:
                    experiment.reset()
                try:
                    experiment.step()
                except RuntimeError:
                    if args.task != "at-bat" or not experiment.failure:
                        raise
                    paused = True
                    print(f'At-bat stopped: {experiment.failure}. Press R to reset.')
            # Render around 50 Hz while physics stays fixed-step. Wall-clock
            # pacing is best-effort only, with no real-time guarantee.
            if experiment.step_count % 10 == 0 or paused:
                if args.task in ("tee", "batting", "at-bat"):
                    label = f'{args.task} | {experiment.phase} | {experiment.data.time:.2f} s | P pause   R reset'
                    if args.task == "batting" and experiment.plan is None and experiment.data.time > .55:
                        label += '\nNo swing'
                    if args.aim and experiment.plan is not None:
                        label += f'\nLateral aim: {1000*experiment.plan.lateral:+.1f} mm'
                    if experiment.exit is not None:
                        label += f'\nBarrel contact | Exit {np.linalg.norm(experiment.exit):.2f} m/s'
                    if args.task == "at-bat":
                        label += f'\n{pitch_label}\nZ overhead | L lane | MPC | Timing {1000*experiment.swing.delay:+.1f} ms'
                        if experiment.failure:
                            label += f'\nStopped: {experiment.failure} | R reset'
                    viewer.set_texts([(None, None, label, '')])
                if args.task == "grip":
                    pos, angle, gap, twist = experiment.errors()
                    left, right = experiment.forces()[:, 0]
                    label = (f'M17 | {experiment.data.time:.2f} s | P pause   R reset   Z zoom   G release\n'
                             f'Finger normal force: L {left:.1f} N / R {right:.1f} N\n'
                             f'Bat error: {pos*1000:.1f} mm / {np.degrees(angle):.1f} deg\n'
                             f'Worst grip: {gap*1000:.1f} mm / {np.degrees(twist):.1f} deg')
                    viewer.set_texts([(None, None, label, '')])
                viewer.sync()
            deadline += experiment.model.opt.timestep
            time.sleep(max(0, deadline - time.monotonic()))
            if time.monotonic() - deadline > 0.1:
                deadline = time.monotonic()
    print(f"Viewer closed; simulated {experiment.data.time:.3f} seconds.")


def set_at_bat_camera(camera, view='field'):
    if view == 'lane':
        from .at_bat import CONTACT_Y, LAUNCH_Y, PLATE_X
        camera.lookat[:] = [PLATE_X, (LAUNCH_Y+CONTACT_Y)/2, .8]
        camera.distance = 21.
        camera.azimuth = 180
        camera.elevation = -14
        return
    overhead = view == 'overhead'
    camera.lookat[:] = [.35, .34, .85] if overhead else [.36, .32, .87]
    camera.distance = 3.27 if overhead else 2.95
    camera.azimuth = 180 if overhead else 155
    camera.elevation = -82 if overhead else -15


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
