# Implemented architecture (M0–M24)

The pinned G1 has rubber hands. Only the grip and batting scenes substitute
compliant finger banks; the other experiments retain the stock geometry.
In `src/humanoid_wbc/`, ownership flows as follows:

1. `simulation/estimated.py` owns the floating-torque MuJoCo plant. Only
   sensor synthesis, evaluation and explicit oracle modes access truth.
   `estimation/sensors.py` emits timestamped IMU (6), encoder (58) and
   pressure (8) vectors. `fusion.py` orders delayed packets, propagates
   the contact-aided ESKF and gates foot corrections. `controller.py`
   reconstructs **separate** MuJoCo data from estimated pose/twist and
   measured joints. World Z is up, SI units, wxyz world-from-body.
2. `control/motion.py` plans one or two world poses with damped IK,
   retimed quintics and sampled clearance checks. `balance.py` computes
   horizontal CoP with bounded LQR or 25 Hz MPC. The optional observer
   or frozen learned correction changes desired acceleration, not torque.
3. `control/whole_body_qp.py` runs at 100 Hz. It combines soft posture,
   hand and CoM objectives with hard dynamics, foot twist stabilization,
   corner force constraints and motor bounds. Only the 29 torques go to
   the 500 Hz plant. `force_allocator.py` is a separate static experiment.
4. `simulation/runtime.py` adds an asynchronous planning worker, C++ ESKF
   and native motor gate. It is not the path for every experiment. Invalid
   or expired commands terminate simulation with zero output. The planner,
   model and OSQP problems remain Python-driven. See [runtime](runtime.md).
5. `tasks/` and `benchmarks/` drive scenarios and score outcomes, independent
   of passive viewers. `telemetry/` writes results; training is offline.
   There is no ROS 2 bridge. Optional batting training is outside the motor loop.
6. `simulation/baseball.py` composes the M15 scene from the floating-torque
   variant. Appended pivot and free-ball joints bring the plant to 44/42/29
   coordinates/velocities/controls. The M4 oracle standing controller receives
   only the robot prefix in separate 36/35/29 data. Its support check runs
   each simulated millisecond and torque updates every 10 ms. The 50 µs
   physics step is local to this scene; M12's 2 ms gate is not used.
   `tasks/baseball.py` scores truth for physics tests, not sensor inference.
   The viewer and headless tests use the same reset and step methods.
7. `simulation/ball_sensor.py` synthesizes 100 Hz observations from ball
   position. `estimation/ball.py` consumes only timestamps, measurements,
   noise and calibration, independently of the humanoid ESKF. The viewer
   displays its prediction; `tasks/tracking.py` scores it against withheld
   simulation samples. Neither output feeds back into the fixture or G1.
8. `simulation/grip.py` adds four passive finger slides and a free bat
   (47/45/29). Named G1 joints map into a separate 36/35/29 controller.
   `control/grip.py`
   generates paired hand references and solves arm IK on a scratch state.
   The 100 Hz `WholeBodyQP` uses the robot-only model and oracle state;
   the 1 kHz plant resolves pad contacts. `tasks/grip.py` and the viewer
   share the experiment. No weld or externally applied bat wrench.
9. `simulation/batting.py` adds a free ball and optional tee. `Swing`
   supplies two hand references and, in MPC mode, a virtual barrel task
   on the controller only. Contact is measured on the independent plant
   bat. `control/interception.py` uses only M16 forecasts and the current
   support/arm model. `tasks/batting.py` scores contact and logs CoM,
   foot reactions and pose errors.
10. `tasks/batting_rl.py` makes one decision from estimated state at 140 ms.
    `tasks/curriculum.py` separates scenario banks. `tasks/coach.py` compares
    saved policies offline. `tasks/batting_benchmark.py` pairs four systems
    on identical pitches, optionally using the C++17 CoM kernel.

See [mathematics](MATHEMATICS.md), [validation](BENCHMARKS.md) and
[readiness](BASEBALL_READINESS.md). The following describes the foundation.

## M0–M2

The repository is a source-checkout Python project. `uv.lock` pins its complete
environment. The vendored G1 description remains byte-for-byte upstream;
`assets/vendor_manifest.json` makes this testable. No hardware communication
or network calls are needed at runtime.

`simulation/model.py` loads the upstream floating-base scene and reports named
joints, bodies, sites, actuator parameters, collision geometry IDs and reference
state. It validates timebase compatibility and detects nonfinite states and
unexpected simulator resets. `RobotInterface` reads copied states and world poses,
and provides an explicit actuator-force-to-generalized-force matrix.

`simulation/variants.py` creates variants in memory:

| Variant | Coordinates / velocities / controls | Purpose |
| --- | --- | --- |
| `floating-kinematics` | 36 / 35 / 29 | Quaternion-aware Jacobian checks; position actuators retained |
| `fixed-position` | 14 / 14 / 14 | M1 two arms on a welded pelvis, waist and legs |
| `fixed-torque` | 14 / 14 / 14 | M2 arms with explicit unity-gear torque motors |
| `floating-torque` | 36 / 35 / 29 | Unsupported double support, full inverse dynamics |

Frozen body transforms are baked from the upstream stand keyframe before removing
joints, preserving the parked pose. Arm joint order and remaining keyframe entries
are regenerated by name. Torque motors keep upstream force ranges (25 Nm for
shoulder/elbow/wrist-roll; 5 Nm for wrist pitch/yaw), unity gear and explicit control
limits. Upstream joint armature, frictionloss and damping are retained. There is
no added joint damping; the motor variant removes the position servo's implicit
velocity feedback and supplies explicit Kd instead. These are modeled limits,
not independently verified physical hardware specifications.

`kinematics/` contains independent homogeneous-transform FK, world site Jacobians,
central-difference verification, wrench mapping and damped position-only IK.
`control/` contains rest-to-rest interpolation, bounded torque PD, a constant-height
LIPM and discrete LQR. `tasks/` combines these into reproducible headless experiments.
CSV contains state/command traces, JSON records criteria and measured outcomes,
and PNG plots use Matplotlib's noninteractive renderer.

The live viewer steps actual MuJoCo dynamics through `LiveExperiment`; it is not
a playback of pre-recorded qpos. It uses the same configurations, IK, trajectory
and PD implementations as the headless demos. Integration tests independently
step both live task modes to verify their final errors and warning counters.
The viewer's wall-clock pacing is best effort; simulation always uses fixed steps.

Failure behavior: invalid inputs raise errors; IK returns an explicit unsuccessful
result when stalled or iteration-limited; torque PD reports requested/clipped torque
and saturation; LIPM rejects an infeasible equilibrium reference and records CoP
clipping. Demo commands exit nonzero if measured acceptance criteria fail. No
failure is converted into a fabricated successful controller command.

Packaging limitation: model/config assets live in the repository, outside the
Python wheel. Use `uv sync --locked` from this checkout. `HUMANOID_WBC_ASSETS` can
point to another complete asset directory; this is not a standalone binary release.
