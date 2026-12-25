# RoboBatter: two-handed batting with a 29-DOF humanoid

[![Field, overhead and full-lane views of the simulated Unitree G1 hitting a 60-foot practice pitch](docs/experiments/robobatter/at-bat.gif)](https://srigan.ca/projects/robobatter/)

**60 feet. 90.9 mph. 450 ms to contact.** In MuJoCo, a Unitree G1 swings
a free bat through 190°, sends a **20 g practice ball** 8.87 m upfield and
recovers without stepping. This swing uses whole-body control, not a neural
network. At the same speed, a [145 g baseball breaks the grip](docs/ROBOBATTER.md#the-60-foot-swing-same-timing-different-load).

**[Watch the videos](https://srigan.ca/projects/robobatter/)** ·
[Five-minute article](docs/ROBOBATTER.md) ·
[Run the swing](#try-the-torque-driven-batter) ·
[Reproduce the study](docs/ROBOBATTER_TECHNICAL.md#reproduce-the-study) ·
[Explore the Python and C++ control stack](#humanoid-wbc-baseline)

## Can learning improve aim?

For a separate experiment, the G1 used a shorter stroke against **145 g
slow lobs from 1.2 m**. A policy trained with proximal policy optimization
(PPO) picked one of three targets: 8 mm left, center or 8 mm right.
The controller still handled timing, grip and balance.

[![Same lob, same contact time: fixed aim lands 50.7 mm off center and PPO lands 1.8 mm off center](docs/experiments/robobatter/aim-pair.gif)](docs/ROBOBATTER.md#what-if-ppo-just-picks-where-to-aim)

*Pitch 42003, slowed to 1/20 speed. Both swings made contact at 1.029 s.
Moving the target 8 mm cut the landing error from 50.7 mm to 1.8 mm.*

Across [512 unseen pitches](docs/experiments/robobatter/aim-512.json),
three PPO policies placed **206–216 controlled returns within 5 cm** of
center, versus **138** for fixed aim and **196** for the nearest forecast.
The trade-off was fewer controlled returns overall: **481–483** for PPO
versus **500** for fixed aim. A fair hit only counts if the robot keeps
both grips, maintains foot contact and returns to its ready pose.

[![Eight controllers on the same 512 lobs. Dark green shows centered returns, light green other controlled returns, and orange failures.](docs/experiments/robobatter/aim-results.png)](docs/ROBOBATTER_TECHNICAL.md#a-second-ppo-experiment-choose-where-to-aim)

## Try the torque-driven batter

From the repository root with [uv](https://docs.astral.sh/uv/), run
the opening swing on macOS. On Linux, replace `mjpython` with `python`.

```sh
uv sync --frozen
uv run mjpython -m humanoid_wbc.simulation.viewer --task at-bat
```

**L** shows the full lane, **Z** switches to overhead, **P** pauses and
**R** resets. The [recorded drill](docs/experiments/robobatter/at-bat.json)
repeats every 6.25 simulated seconds.

The machine releases a **20 g practice ball 60 ft (18.288 m)** from the
crossing plane at 40.64 m/s horizontally (90.9 mph). Flight is gravity-only.
Add `--regulation-ball` for the [145 g stress case](docs/experiments/robobatter/at-bat-regulation.json):
the barrel makes contact, but the grip guard stops the trial. This is
not a successful regulation-baseball return.

MPC plans balance, a whole-body controller commands joint torques, and
both grippers hold a free bat by contact. The machine throws the same
pitch each time. `--trial 1` changes the camera noise seed, not the pitch.
The ball tracker adjusts swing timing by up to 4 ms. No checkpoint is
required.

<details>
<summary>More batting demos: tee, tracked lobs, grip release and the ball-tracking lab</summary>

```sh
uv run mjpython -m humanoid_wbc.simulation.viewer --task tee
uv run mjpython -m humanoid_wbc.simulation.viewer --task batting --trial 43
uv run mjpython -m humanoid_wbc.simulation.viewer --task batting --validation-level 3 --trial 3
uv run humanoid-wbc demo --task tee
```

The first viewer hits from a stationary tee. The second tracks a slow,
descending lob with noisy measurements and uses whole-body MPC. The third
replays the former support-loss case (seed 20033) without training. Press
**P** to pause or **R** to replay. Use `python` on Linux. All three use the
physical grip below. These are short, upright strokes, not full-speed
baseball swings. The separate `baseball` task is still the M15 fixture.

[Training and replay](docs/ROBOBATTER_TECHNICAL.md#reproduce-the-study) ·
[Paired results](docs/BENCHMARKS.md) · [Failures](docs/FAILURE_ANALYSIS.md).
The [original PPO correction](docs/ROBOBATTER.md#four-controllers-128-unseen-pitches)
and MPC alone both passed 107 of 128 lobs. The newer aim policy changes
placement on a different, compact stroke.

## Try the G1 grip demo

```sh
uv sync --frozen
uv run mjpython -m humanoid_wbc.simulation.viewer --task grip
uv run humanoid-wbc demo --task grip
```

Use `python` instead of `mjpython` on Linux. **P** pauses, **Z** zooms,
**G** opens both grippers and drops the bat, and **R** resets.

[![Open both grippers and the free bat falls, shown in close-up and full-body views](docs/experiments/robobatter/grip-release.gif)](docs/ROBOBATTER.md#how-do-you-know-the-robot-is-holding-the-bat)

The G1 starts with an upright bat, shifts and tilts it, then returns to
ready. The free bat is held by friction between opposed spring-loaded
finger pads on both wrists, not a weld. The grippers are simplified
simulation hardware, not stock G1 fingers. [Method](docs/math/M17.md) ·
[Measured results](docs/BENCHMARKS.md#m17-two-hand-manipulation).

## Try the baseball physics and tracking lab

The G1 balances independently. A separate pivot fixture hits the ball through
MuJoCo contact. This separate scene does not use the M17 grip controller.

```sh
uv sync --frozen
uv run mjpython -m humanoid_wbc.simulation.viewer --task baseball --start-paused
```

On Linux use `python` instead of `mjpython`. Click the viewer, press **Z**
for a close-up and **P** to play. **R** repeats the same launch. **N** cycles
impact, stationary tee and pitch. **L** launches a new seeded pitch. The
gold frame is the strike zone, blue cylinder the launcher, green patch the
field target and cyan dots the simulator's true ball trail. Press **L**
to see the stereo filter forecast in orange and its green two-sigma
crossing ellipse. **R** repeats the same noise and missing frames.
Playback slows the impact window and pauses at the end.

```sh
uv run humanoid-wbc demo --task baseball
uv run python benchmarks/baseball.py
uv run humanoid-wbc benchmark --scenario tracking --seed 16000 --seeds 50
```

See [physics](docs/math/M15.md), [tracking](docs/math/M16.md) and
[measured results](docs/BENCHMARKS.md). No GPU or
new package is required.

</details>

## Humanoid-WBC baseline

**M14 simulation release** · [Watch the recorded reach](docs/experiments/m14/reach.mp4)
· [440-trial evaluation](docs/release.md) · [Learned vs classical correction](docs/math/M13.md)

[![G1 reaching through a 5 N torso push, with hand, estimator and balance traces](docs/experiments/m14/dashboard.png)](docs/experiments/m14/reach.mp4)

**[M14 revalidation](docs/BENCHMARKS.md)** · [Baseball readiness](docs/BASEBALL_READINESS.md)
· [Remaining failures](docs/FAILURE_ANALYSIS.md)

After correcting rigid-foot constraints, MPC and LQR each recovered 20/20
forward 15 N pushes and 20/20 in each cardinal 5 N direction. Other headings
still exposed contact loss. The video and original release above predate
these fixes. This is fixed-foot simulation, not batting, walking, hardware
or hard-real-time validation. ROS 2 is outside this release.

## How commands reach the simulator

```text
IMU + encoders + pressure -> contact-aided ESKF -> estimated robot state
                                      |              |
                              25 Hz CoP MPC     pose planner / IK
                                      |              |
                               100 Hz inverse-dynamics QP
                                        |
                               500 Hz torque hold -> MuJoCo
```

The [balance planner](docs/math/M9.md) uses `a_xy = (g/h)(com_xy - cop_xy)`.
The optional [observer](docs/math/M11.md) or frozen residual subtracts an
acceleration correction **before** solving `M qdd + bias = B tau + Jᵀ f + passive`.
The QP constrains contact acceleration, friction and motor torque. The
[hand planner](docs/math/M10.md) supplies soft pose objectives. Simulator truth
is for sensor synthesis, explicit oracle runs and evaluation, not normal
[estimated feedback](docs/math/eskf.md).

For a clean build follow [runtime setup](docs/runtime.md), then:

```sh
uv run python benchmarks/release.py --smoke
uv run python benchmarks/release.py
uv run python benchmarks/replay.py  # requires ffmpeg with libx264 and offscreen GL
```

The replay is a five-second MuJoCo run at half speed. The model comes from
[MuJoCo Menagerie](assets/provenance.md); no proprietary challenge assets
are required. See [release evidence and limitations](docs/release.md).

<details>
<summary>Earlier experiments: native runtime, reaching, balance, standing and kinematics</summary>

## Run M12 headlessly

With Eigen and GoogleTest installed, rebuild the native library even if you
previously built M7. No ROS installation is required for these commands.

```sh
uv sync --frozen
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
uv run python benchmarks/runtime.py
./build/wbc_runtime artifacts/m12/commands.txt
```

The Python command runs five simulated seconds of two-hand feedback and
automatically invokes the C++ trace reader. The last command repeats only
the native watchdog and telemetry stage. Use `--scenario cancel` on the
Python command for interrupted motion.

## Watch M11 in 3D

Press **B** during standing to apply a 5 N simulated push. The overlay shows
estimated horizontal acceleration mismatch. Omit `--observer` for the fixed
controller. The interactive push lasts 100 ms; the benchmark uses 200 ms.

```sh
uv run mjpython -m humanoid_wbc.simulation.viewer --task motion --scenario stand --observer
uv run humanoid-wbc benchmark --scenario disturbance --seed 100 --seeds 5
```

## Watch M10 in 3D

On macOS, from the repository root:

```sh
uv run mjpython -m humanoid_wbc.simulation.viewer --task motion
```

Use `python` instead of `mjpython` on Linux. The viewer starts with both
hands, then pauses at 5 simulated seconds. Click the window for keyboard input.
**Z** toggles close-up (the hands move only a few centimetres), **P** pauses
or resumes, **R** resets and replays, **B** applies a simulated 5 N torso push
for 100 ms, and **N** cycles through `both`, `static`, `moving`, `cancel`,
`stand` and `unreachable`. Start directly with e.g. `--scenario moving`.
The unreachable goal intentionally stops the trial; use **N** to move on.
Close the window to quit.

Orange hand markers show goals, cyan dots show the current planned paths,
and green marks actual hand positions. Floor markers show commanded CoP
(orange) and actual horizontal CoM (green). The overlay reports tracking
error and foot slip. This is live ESKF/MPC simulation, not hardware control.

For numerical results without a window:

```sh
uv run humanoid-wbc benchmark --scenario motion --seed 42 --seeds 5
uv run humanoid-wbc benchmark --scenario balance --seed 42 --seeds 5
```

## Optional C++17 core — M7

M7 adds Eigen-based FK, bounded LQR feedback and exact LIPM propagation behind a
checked Python/native interface. Whole-body standing/reaching remains Python.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
uv run humanoid-wbc demo --task lipm --backend cpp
```

Six native tests and 75 Python tests passed, including numerical parity checks.
The default backend remains Python. See [M7 contracts, reproduction and actual
latency results](docs/math/M7.md). No interactive testing is required for this port.

---

## Coordinated reaching and disturbance evaluation — M5/M6

M5 adds a live, floating-base one-hand reaching task. M6 adds reproducible paired
push, mass-mismatch and measurement-noise evaluation, with explicit abort/censoring
and recovery reporting. Interactive testing is deferred; automated validation ran.

```sh
uv run humanoid-wbc demo --task reach
uv run humanoid-wbc benchmark --scenario push-recovery --seed 42
# When ready for visual testing:
uv run mjpython -m humanoid_wbc.simulation.viewer --task reach --start-paused
```

P starts/pauses; R resets; `--trial 1` or `--trial 2` selects another target.
The benchmark writes substantial per-step CSV logs under ignored `artifacts/m6`.
It reports outcomes, including failures, rather than treating a rejected solver
as success. The initial measured campaign contains 280 runs across seven regimes.

All three integrated reach targets met the 10 mm threshold. WBC recovered from
the tested 2–10 N, 0.1 s pushes; 50 N pushes stopped both controllers, and the
10% torso mismatch cases missed recovery tolerances despite remaining upright.
See [M5/M6 methods and measured results](docs/math/M5_M6.md).

Silent replay generation from an existing trace:

```sh
uv run python -m humanoid_wbc.simulation.replay artifacts/m5/integrated_reach_0.csv --output artifacts/m5/reach_replay.gif
```

---

## Live standing controller — M4

The floating-base G1 standing controller is ready for visual testing. It uses
29 explicit joint torque motors, actual simulated foot contact, and no welds,
external support forces, or direct optimized-force injection.

```sh
uv run mjpython -m humanoid_wbc.simulation.viewer --task stand --start-paused
```

Press **P** to run/pause and **R** to reset. Close the window to quit.
The nominal motion is intentionally quiet: the robot maintains its standing pose.
Loss of any modeled foot-corner contact stops this double-support demo. Large
mouse perturbations are not a validated push-recovery test.

Headless reproduction:

```sh
uv run humanoid-wbc demo --task stand
uv run pytest -q
open artifacts/m4/standing.png
```

Three 10-second trials (nominal and ±0.02 rad initial waist-pitch offsets) passed;
maximum foot slip was about 1.2 mm. All 56 tests passed. See
[the M4 design and limits](docs/math/M4.md) and [progress](docs/PROGRESS.md).

---

## Humanoid WBC — simulation foundations

M0, M1 and M2 are implemented: a pinned Unitree G1 MuJoCo model, tested
kinematics/IK, fixed-base reaching, torque PD with gravity compensation, and
an isolated LIPM/LQR balance experiment. This section records the original
foundation tests, not the later full-body balance benchmarks.

Final verification: **42 tests passed**; both live MuJoCo task viewers launched
successfully on this Apple Silicon Mac.

## Run visually on this Mac

From a terminal:

```sh
uv sync --locked
uv run mjpython -m humanoid_wbc.simulation.viewer --task fixed-base-reach --start-paused
```

Press **P** to start/pause, **R** to reset, and close the window to quit. The red
sphere marks the hand target. Use MuJoCo's normal mouse camera controls and Help
panel. The target motion takes one second, followed by a hold; reset to repeat it.
Use `--trial 1` or `--trial 2` for the other preselected targets. This runs live
physics, not a saved animation. The pelvis, waist and legs are welded in M1/M2.

Compare the M2 torque controller in separate viewer runs:

```sh
# PD plus gravity compensation (default)
uv run mjpython -m humanoid_wbc.simulation.viewer --task joint-pd --start-paused

# Same trajectory and gains, without gravity compensation
uv run mjpython -m humanoid_wbc.simulation.viewer --task joint-pd --no-gravity-compensation --start-paused
```

The left shoulder moves +0.3 rad and then holds. A normal terminal Python process
is sufficient for headless tests; macOS passive viewing uses `mjpython` to satisfy
the main-thread GUI requirement. `--duration 3` auto-closes a viewer after three
wall-clock seconds and is useful for a launch check. On other platforms, the same
module can be launched with `uv run python -m ...` when appropriate.

The LIPM is a separate mathematical model. View its measured plot with:

```sh
uv run humanoid-wbc demo --task lipm
open artifacts/m2/lipm/lipm.png
```

## Reproduce the checks

Python 3.11 and dependencies are managed by uv; no GPU or ROS is required.
The repository includes the pinned G1 assets, so no download is needed at runtime.

```sh
uv sync --locked
uv run pytest -q
uv run humanoid-wbc inspect --output artifacts/m0/model_metadata.json
uv run humanoid-wbc smoke --output artifacts/m0/smoke.json
uv run humanoid-wbc demo --task fixed-base-reach
uv run humanoid-wbc demo --task joint-pd
uv run humanoid-wbc demo --task lipm
```

Each demo writes CSV trajectories, a JSON summary with acceptance criteria and
actual measurements, and a PNG plot. A failed experiment exits nonzero. Results
are kept under ignored `artifacts/`; compact evidence is also in
[`docs/experiments`](docs/experiments). Use `--output PATH` to retain separate runs.
To experiment, copy a YAML file from `configs/`, edit it, and pass `--config PATH`
to the corresponding demo or viewer. Large/unreachable targets can fail IK;
larger perturbations can exceed the simplified controller's capabilities.

## Measured outcomes

| Milestone | Result |
| --- | --- |
| M0 | 1,000 steps / 2 simulated seconds, finite state, no MuJoCo warnings |
| M1 | Three fixed-base reaches; final errors 1.50, 1.47 and 1.84 mm (10 mm threshold) |
| M2 torque PD | Settled shoulder RMSE: 0.02814 rad without compensation; 0.0001085 rad with gravity compensation |
| M2 LIPM | Both axes recover the specified initial offsets and impulses; deliberately out-of-support initial state fails to recover |

The measured PD trajectories had no saturation or joint-limit violations.
These narrow deterministic tests are not broad robustness benchmarks. LIPM
results do not demonstrate G1 balance, and holding a standing pose in M0 is not
validation of a balance controller. No hardware deployment has been attempted.

## How it works

M0 loads and inspects the simulator model. M1 obtains hand/foot poses, checks
Jacobian derivatives in floating-base tangent space, then uses damped
least-squares IK and joint position servos to reach nearby Cartesian targets.
M2 switches to a separately named fixed-base model with explicit torque motors
and compares torque PD with/without gravity compensation. Separately, LQR
stabilizes a constant-height inverted pendulum with bounded centre of pressure.

Read [`docs/math/M0_M2.md`](docs/math/M0_M2.md) for equations, units, frames,
signs, assumptions and sources; [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
for interfaces and variants; [`docs/PROGRESS.md`](docs/PROGRESS.md) for commands,
actual results and the next milestone. The supplied plan is preserved at
[`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).

## M3 static contact-force allocation

Run `uv run python -m humanoid_wbc.tasks.force_allocation` and open
`artifacts/m3/allocation.png`. This demonstrates constrained load sharing over
eight synthetic foot corners, shifted CoM redistribution, and explicit
infeasibility reporting. It does not yet drive the G1. The cumulative test suite
now has 49 passing tests. See `docs/PROGRESS.md` for equations and measured results.

</details>

## Attribution

Robot assets are from [MuJoCo Menagerie at the pinned revision](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_g1),
derived upstream from Unitree's public description. The upstream BSD-3-Clause
license is preserved in [`assets/vendor/unitree_g1/LICENSE`](assets/vendor/unitree_g1/LICENSE).
See [`assets/provenance.md`](assets/provenance.md) and the SHA-256 manifest.
MuJoCo, NumPy, SciPy and Matplotlib provide existing simulation/numerical tools;
the adapters, controllers and tests here are implemented independently. No private
Nimble challenge source is included.
