# Progress

## RoboBatter follow-up

The [60-foot drill](ROBOBATTER.md#the-60-foot-swing-same-timing-different-load)
uses a 450 ms machine pitch and a model-based swing. The 20 g practice
ball produced fair returns and recovery for eight camera seeds. The 145 g
ball triggered the grip guard at impact. Neither case uses PPO.

[Illustrated results](ROBOBATTER.md) · [Reproduction](ROBOBATTER_TECHNICAL.md#reproduce-the-study)

The [compact aim study](ROBOBATTER_TECHNICAL.md#a-second-ppo-experiment-choose-where-to-aim)
trained three PPO policies on 1,024 lobs. On 512 separate pitches they
centered 206–216 controlled returns versus 138 for fixed center and
196 for nearest forecast. Fixed center had fewer foot-contact stops
and more controlled returns overall (500 vs 481–483).

The timing and lateral targeting fixes restored both failed L3 pitches with MPC alone.
The revised curriculum cleared every gate. On the first 24 stress pitches,
predictive, MPC and MPC + PPO each passed 22; fixed timing passed 17.
On [128 additional lobs](experiments/robobatter/study-128.json), fixed
timing passed 92, predictive 112, and both MPC variants 107. All three
adaptive controllers declined 16 faster lobs. The two MPC variants
also lost foot contact on the same five slower lobs during windup.
The milestone entries below describe the original experiments.

## M24 — paired CPU evaluation

Six unseen lobs per system. Fixed timing passed 4/6; predictive, MPC
and PPO each passed 5/6. All four recorded five fair landings; two
fixed swings lost finger contact and all adaptive modes declined the
same pitch. The short stroke and small sample do not validate fast
batting or establish a learning gain. [Results](BENCHMARKS.md) ·
[Reproduction](math/M18_M24.md). 157 Python and 14 native tests passed.
The optional C++17 CoM kernel ran in the MPC paths. ROS 2 remains excluded.

## M23 — offline coaching tools

The deterministic fixed selector and a failure-driven checkpoint selector
both scored 2/2 on a new paired L3 validation bank. No gain. Structured
Python tools are available to a supervising agent; no hosted LLM is used.
An explicit [bounded proposal](../configs/coach.json) also ran four CPU
episodes; [its replay](experiments/m23/coach-agent.json) tied 2/2.

## M22 — curriculum implemented, promotion stopped

The stationary prerequisite passed. Four training episodes per level:
L2 passed 4/4 validation lobs. L3 passed 2/4 (one no-swing and one
double-support guard), below 75%. L4–8 are configured but not mastered
or trained in this run. Final stress evaluation is independent of promotion.

## M21 — bounded CPU PPO pilot

Eight simulated training episodes, seven successful. On three unseen
validation pitches both unchanged MPC and the restored residual policy
passed 2/3. Both stopped on seed 11001 for foot contact loss. No
demonstrated improvement. [Training](experiments/m21/learning.json) ·
[Validation](experiments/m21/validation.json).

## M20 — slow whole-body stroke

Added a barrel twist objective, waist/hip counter-rotation, knee and ankle
references and 25 Hz MPC. The four M19 development pitches all produced
forward returns and recovery, with 0.414–0.435 m/s forward barrel speed.
This does not establish aggressive swing stability.

## M19 — slow pitch interception

Gravity-only pitches from 1.2 m away, speeds 1.18/1.25/1.32/1.40 m/s
(seeds 42–45), all returned forward in both modes. Absolute timing
errors vs commanded contact were 0.75/1.84/2.55/6.96 ms predictive
vs 63/28/7/46 ms fixed. A 0.30 m lateral miss was declined. These are
high, descending lobs, not fastballs. Prediction updates until commitment.

## M18 — low-speed tee contact

`uv run humanoid-wbc demo --task tee` completes an unsupported grip,
windup, barrel strike, follow-through and recovery. One 3.3 s simulation:
contact at 1.406 s, 0.438 m/s exit, 0.831 mm peak sampled grip error.
The tall tee and short angular stroke test contact, not regulation batting.
Native macOS viewer startup initially failed in `_Simulate`; tee and
moving-pitch viewers subsequently launched and closed successfully.

## RoboBatter M17 — physical two-hand grip

The G1 now repositions a loaded bat using coupled arm IK and the existing
torque WBC. Replaced the wrist attachment with four compliant slides.
Both hands support the free bat for six seconds; opening them releases it.
[Method](math/M17.md) · [Results](BENCHMARKS.md).

## RoboBatter M16 — projectile tracking validated

Implemented independent position KF and stereo EKF tracking, paired
baselines, noisy observations, dropouts, innovation gating and a 3D
plate forecast. Across 50 held-out pitches, the position KF's crossing
RMSE was 28.3 mm nominal and 39.2 mm degraded. See the [comparison](BENCHMARKS.md)
and [model limits](math/M16.md). 147 Python and 14 native tests passed.
The G1 stands independently in the tracking scene.

## RoboBatter M15 — baseball physics validated

Added the isolated fixture, seeded launcher, stationary tee, visual zone
and field, 3D playback and headless telemetry. The G1 stands independently;
the bat is not attached to a hand. Five demo cases and 24 impact cases
passed their [specified checks](BENCHMARKS.md#m15-baseball-physics).
The 100 microsecond sensitivity probe is too coarse for accurate exit speed.
At 50 microseconds, peak penetration was 0.785 mm or less in the sweep.
The gravity-only baseline preceded optional drag and spin checks.
See [derivation and commands](math/M15.md) and [negative results](FAILURE_ANALYSIS.md#m15-physics).
Full suite: 142 Python and 14 native tests passed. macOS viewer launch and
timed close verified. No dependency or vendor changes.

## RoboBatter M14 revalidation (historical)

Audited [M0–M7](IMPLEMENTATION_PLAN.md) and the superseding
[M8–M14 plan](ADVANCED_IMPLEMENTATION_PLAN.md) against the source tree,
tests and stored experiments. No repository AGENTS.md was present. The
older entries below are chronological snapshots, not current scope.

| Stage | Status and evidence | Boundary |
|---|---|---|
| M0 | Verified: pinned G1, asset integrity and simulation tests | Source checkout, not standalone wheel |
| M1 | Verified: FK, tangent Jacobians, wrench mapping, damped IK | Local convergence only |
| M2 | Verified: bounded PD and LIPM/LQR tests | Fixed arms and reduced model |
| M3 | Verified: `force_allocator.py` and feasibility tests | Static synthetic patches |
| M4 | Verified: three unsupported 10 s stands | Corrected foot constraints, double support only |
| M5 | Verified: three integrated Cartesian reaches | Two posture-only misses |
| M6 | Partial envelope: paired pushes and recovery checks | Not all disturbances recover; historical campaign not repeated in full |
| M7 | Verified: C++17 kernels, GTest and Python parity | Not a full native controller |
| M8 | Verified: timestamped sensors and 21-error-state ESKF, two backends | Local anchored pose; IMU-only drifts |
| M9 | Verified: bounded LQR and constrained MPC feeding WBC | No centroidal momentum prediction |
| M10 | Verified in slow envelope: IK, retiming, replanning and two-hand tracking | Soft tasks, sampled geometry, no grasp |
| M11 | Implemented: observer tests and archived paired study | Bounded correction, no parameter identification; no new full M11 campaign |
| M12 | Partial: native gate, queues, replay and hybrid runtime tested | Expirations remain; ROS 2 Jazzy not implemented |
| M13 | Implemented: frozen residual tested, prior CPU training evidence | Supervised, not RL; training not repeated; prior observer was better |
| M14 | Revalidated: complete paired rerun, release tools, historical replay and CPU workflow | Not all trials passed; no hardware or hard-real-time validation |

The clean baseline passed 131 Python and 14 C++ tests. Two new regression
tests failed before fixes and passed afterward (133 Python, 14 native).
Fresh full campaigns: 347 then 384 completed, 40 required aborts each,
53 then 16 unexpected stops. See [commands and evidence](BENCHMARKS.md),
[failure analysis](FAILURE_ANALYSIS.md), [architecture](ARCHITECTURE.md),
[mathematics](MATHEMATICS.md) and [decisions](DESIGN_DECISIONS.md).

[Baseball readiness and proposed next steps at M14](BASEBALL_READINESS.md)
separate tested slow motion from unverified high-speed, loaded operation.

## Historical milestone log

## M0 — passed

Initial repository: empty Git repository on `main`, no commits or user files.
Machine: Apple Silicon arm64, macOS 26.6.2. System Python 3.14.7;
project Python 3.11.16 selected with uv. Installed uv 0.14.0 via Homebrew.
Dependencies and full resolution are recorded in `uv.lock`; observed environment
is in `artifacts/m0/environment.json`.

Commands actually run:

```sh
brew install uv
uv init --package --python 3.11 --name humanoid-wbc
uv add mujoco numpy scipy osqp matplotlib pyyaml
uv add --dev pytest
uv run pytest -q
uv run humanoid-wbc smoke --output artifacts/m0/smoke.json
uv run humanoid-wbc inspect --output artifacts/m0/model_metadata.json
```

Results: **3 tests passed**. G1 compiles with nq=36, nv=35, nu=29.
The 1,000-step smoke simulated 2.0000000000000013 s at 0.002 s/step, all
state finite, all seven warning counters zero. Initial/final pelvis height:
0.790000 / 0.791614 m. The upstream position actuators held the stand-keyframe
angles; this is **not a validated balance controller**. Viewer entry point exists
but interactive display has not been tested. Source model and license are pinned
and hashed in `assets/provenance.md` and `assets/vendor_manifest.json`.

## M1 — passed

Contract: world XYZ/Z-up, metres/radians/seconds, rotations map local to world,
quaternions wxyz. Twist/wrench ordering is [linear, angular] / [force, moment].
IK solves Cartesian position only with explicit joint subset, damping, line search,
step and joint limits. No collision avoidance guarantee. Fixed-base demos lock
pelvis, waist and legs structurally, with independent arm position actuators.

Commands: `uv run pytest -q` (25 passed), then
`uv run humanoid-wbc demo --task fixed-base-reach --output artifacts/m1` (exit 0).
Four independent two-link FK configurations agree with MuJoCo at 1e-12 tolerance.
World spatial Jacobians for both hands and feet pass central differences at three
seeded floating-base configurations (atol 2e-7, rtol 2e-6, perturbation 1e-6).
Virtual work and unactuated base residual checks pass. Three position IK targets
converged to 0.0555, 0.0372 and 0.0942 mm error; unreachable target returned failure.
Three 3-second position-servo trials ended at 1.5001, 1.4691 and 1.8370 mm error
against a predeclared 10 mm threshold, with no simulator warnings. Physics 500 Hz,
control 100 Hz. CSV state trajectories, generated XML, plot and summary saved in
`artifacts/m1`. The preset targets are local, reachable tests, not workspace coverage.

## M2 — passed

Fixed-base torque PD and isolated LIPM/LQR only. No full humanoid balance claim.
Commands actually run (all exit 0):

```sh
uv run humanoid-wbc demo --task joint-pd
uv run humanoid-wbc demo --task lipm
uv run mjpython -m humanoid_wbc.simulation.viewer --task fixed-base-reach --duration 2
uv run mjpython -m humanoid_wbc.simulation.viewer --task joint-pd --duration 3
```

Torque model: 14 arm hinge joints, 14 explicit unity-gear motors, structurally
fixed pelvis/waist/legs. Small known actuator commands were verified against
generalized actuator force. Position actuators are rejected by the torque guard.
The gravity bias sign agrees with a finite-difference potential-energy gradient.

Four-second shoulder ramp/hold comparison, identical reference/gains/timebase:

| Controller | Settled RMSE (rad) | Whole trajectory RMSE (rad) | Maximum commanded torque (Nm) |
| --- | --- | --- | --- |
| PD | 0.02813746 | 0.02670542 | 2.33575 |
| PD + gravity | 0.00010848 | 0.00253590 | 2.48808 |

Both runs had zero saturated actuator samples, zero measured joint-limit
violations, and zero MuJoCo warnings. Settled error uses the last one second;
the predeclared compensated RMSE limit was 0.015 rad. Gains/criteria were not tuned
after the observed results. CSV, plot and generated torque-model XML are in
`artifacts/m2/joint_pd`.

LIPM: height 0.75 m, mass 35 kg, sample 0.01 s, Q=diag(10,1), R=1.
Measured discrete gain K=[-4.04875142, -1.20507832]; closed-loop eigenvalues
0.96879085 and 0.87221051, versus unstable open-loop eigenvalue 1.03682824.
The configured x/y initial offsets recover in 0.89/0.67 s. The x/y impulses at
1 s recover in 0.35/0.05 s after the impulse. A separate 10/5 mm reference-step
experiment settles in 0.67/0.45 s. Each recovery is entry into both the 2 mm
position and 5 mm/s velocity tolerance, sustained for 0.5 s; confirmation occurs
0.5 s after entry. The configured feasible cases had zero CoP clipping.
The deliberately out-of-support 0.3 m initial state clipped all 501 samples and
did not recover. Open-loop divergence is a mathematical comparison outside the
model's physical validity at large offsets. Logs and plots (including explicit
reference-step responses) are in `artifacts/m2/lipm`.

## Final verification and visual handoff

`uv sync --locked` succeeded. Final `uv run pytest -q`: **42 passed in 1.28 s**.
The suite includes pinned asset integrity, singular IK, named actuation mapping,
gravity sign, PD saturation, analytical ZOH, Riccati residual, support bounds,
continuous recovery dwell, nonzero reference tracking, and headless stepping of
the live viewer controllers. All three demo commands passed their configured
acceptance gates. `python -m compileall -q src` succeeded. Raw command output and
exit statuses are under `artifacts/verification`; compact measured JSON evidence
is copied to `docs/experiments`.

Both macOS passive viewer launch checks succeeded and closed cleanly after
2.000/3.000 simulated seconds. An offscreen 640×480 G1 frame and experiment plots
were generated and visually inspected. An initial 960×720 rendering attempt
exceeded the model's default framebuffer; rendering at its supported size fixed
that preview-only issue. The final preview is `artifacts/m1/mujoco_preview.png`.
Manual key/mouse interaction remains for the user's visual test; the GUI launch
and underlying live physics controllers have been tested.

Use the README's `mjpython` commands with `--start-paused`; P starts/pauses and R
resets. Live viewer code uses actual physics, not qpos playback. Generated XMLs
contain machine-specific absolute mesh paths and should be regenerated on another
machine; portable vendor files and generators are in the repository.

M4–M8 remain unimplemented. Next action: user visually tests M1/M2, then optionally
authorizes M3 contact-force allocation. No unassisted full-body balance, G1 push
recovery, C++ core, or hardware capability is claimed. No files were committed,
pushed or deployed.


## M3 — static allocation passed

Implemented `control/force_allocator.py` with OSQP and a reproducible module demo.
World Z-up forces are in N; moments are in Nm about the supplied CoM. Eight
explicit active contact corners represent two synthetic rectangular foot patches
(0.20 x 0.08 m, centred at y=±0.10 m). These are declared modeled contacts, not
measured G1 contacts. Contact geometry integration belongs to M4.

The wrench map stacks identity blocks over cross-product matrices of
r_i = contact_i - CoM. The QP minimizes one half the squared contact-force norm
subject to exact desired wrench tracking, unilateral bounded normals and an inner
friction pyramid: |fx|,|fy| <= mu/sqrt(2) fz. This M3 version deliberately uses
hard wrench equality rather than soft weighted tracking: an impossible requested
wrench is reported infeasible instead of silently approximated. Static desired
force is (0,0,mg); dynamic callers would supply m(a_com - gravity_vector).
Corner forces produce moments through lever arms; no point supplies an arbitrary
free moment. Normal load is bounded at 200 N per corner; friction coefficient .6.

Solver matrices are set up once per geometry; wrench bounds update in place and
OSQP warm starts subsequent solves. Geometry/CoM changes require a new allocator.
Only solved status plus independently checked force, friction and wrench residuals
returns forces. All other statuses return no forces; no torque fallback exists.
The allocator does not apply external forces or joint torques to MuJoCo.

Actual commands: `uv run pytest -q` — **49 passed in 1.83 s**;
`uv run python -m humanoid_wbc.tasks.force_allocation` — exit 0.
35 kg symmetric stance gives 42.91875 N per corner, total 343.35 N;
maximum wrench residual 5.68e-14. CoM shifted +0.04 m in y redistributes
load toward the left foot, residual 1.78e-15. Excessive horizontal force returns
`primal infeasible`. Tests also reject negative normal demand, excessive total
load and impossible moment. CSV, JSON and plot are in `artifacts/m3`.

Next: review static force allocation; M4 floating-base torque dynamics and
standing remain unimplemented. M3 is not a new humanoid balance controller.


## M4 — standing accepted for visual testing

User authorized M4; implementation remained direct with no sub-agents.
Added the separately named floating-torque variant, full-body inverse-dynamics
QP, shared live/headless standing runner, guarded failure behavior, and tests.
Design, equations, conventions and limits: `docs/math/M4.md`.

Actual commands and evidence:

- `uv run humanoid-wbc demo --task stand`: exit 0, three 10.000 s trials passed.
- `uv run pytest -q`: **56 passed in 5.45 s**.
- `uv run mjpython -m humanoid_wbc.simulation.viewer --task stand --duration 3`:
  exit 0; GUI launched and completed 3.000 simulated seconds.
- Offscreen frame rendered after a full nominal 10 s run.

Maximum horizontal foot slip: nominal 1.1985 mm, +0.02 rad waist offset
1.2001 mm, -0.02 rad 1.1969 mm. Maximum pelvis tilt respectively 0.00007875,
0.00438491 and 0.00450739 rad. Maximum CoM errors were 1.6148, 1.8459 and
1.7871 mm. Maximum accepted constraint violations were 7.73e-6, 4.34e-6,
and 1.21e-5. No fall or solver rejection occurred in these trials.
The nominal control-update compute p50/p95/p99 was 0.642/0.908/1.883 ms;
these measurements are desktop compute observations, not real-time guarantees.

JSON and per-step CSV with actual left/right contact loads, counts, pose metrics,
constraint residual and maximum command torque are in `artifacts/m4`.
A compact snapshot is in `docs/experiments/m4_standing.json`.
Tests verify actuator-force mapping on the free-base model, no welds or injected
forces, 10-second support at each configured offset, torque bounds, contact-loss
shutdown, fall detection/reset and Jdot tangent differences. Vendor integrity
checks still pass. Interactive mouse perturbations remain for the user's test;
large disturbances and contact switching are outside the demonstrated envelope.

Visual command: `uv run mjpython -m humanoid_wbc.simulation.viewer --task stand --start-paused`.
P starts/pauses; R resets. M5 reaching and M6 disturbance benchmarks remain pending.


## M5/M6 — implemented and bounded evaluation completed

User authorized direct implementation of M5 and M6, deferring interactive testing.
Added Cartesian hand acceleration task, analytic rest-to-rest references, IK
preflight and speed/acceleration guards, matched fixed/posture/integrated reach
comparisons, shared live reach experiment, CSV configuration replay rendering,
and paired seeded disturbance evaluation. Method and limitations: `math/M5_M6.md`.

M5 first run missed 10 mm on two targets (16.70 and 24.29 mm). Revised hand task
gains/weight while retaining targets/tolerance; final integrated errors 3.589,
5.447 and 1.121 mm. All three six-second trials completed without contact loss.
Matched posture-only errors were 19.773, 27.350 and 5.783 mm; fixed-base errors
1.463, 1.478 and 1.768 mm. Baselines are retained including their missed targets.

M6: 20 paired seeds (42–61) per regime, 280 total runs. WBC met recovery in all
nominal, 2 N, 5 N, 10 N and small-noise trials. Both controllers stayed upright
but missed the recovery tolerances under 10% torso mass/inertia mismatch. Both
controllers stopped early in all twenty 50 N push trials. Early stops are censored
rather than reported as successful recovery or proven absence of falls.
A 100 N one-seed probe is retained separately, not counted in the campaign.

Actual commands: `uv run humanoid-wbc demo --task reach` (final exit 0);
`uv run humanoid-wbc benchmark --scenario push-recovery --seed 42` (initial six
regimes, exit 0), followed by the same runner on a 20-seed 50 N supplemental config.
Results/traces are combined under artifacts/m6. Full config now includes all seven
regimes. Replay GIFs were generated from successful reaching and a rejected push.
`uv run pytest -q`: **62 passed in 8.41 s**; source compilation also passed.
An initial benchmark setup issue (mj_setConst altered data's reference state) was
fixed by preserving/restoring initial q/v; empty timing samples are handled.
Torque diagnostics were postprocessed from saved command traces for the initial
campaign, and are now emitted directly by the runner.

No interactive GUI was launched for these milestones. Next: user visual testing
when ready; larger-push/contact-switching capability, payload adaptation and
moving-hand disturbance testing remain outside this demonstrated envelope.
M7 C++ and M8 research extensions are not started.


## M7 — C++ numerical core accepted

User requested M7; direct implementation, no delegation. Ported verified planar
FK, bounded LQR feedback and exact LIPM propagation to C++17/Eigen; retained
Python references and SciPy gain design. Added CMake, a versioned C ABI, checked
ctypes adapter, six GTests, thirteen Python parity tests, selectable LIPM demo
backend and native/FFI latency measurements. No threads/command buffer were
added because the current interface is synchronous and has no queue consumer.
No new dependency installation was necessary. Full details: `math/M7.md`.

Commands actually run: CMake Release configure/build (exit 0), CTest (6/6 passed),
`uv run pytest -q` (75 passed in 8.29 s), C++-backed LIPM demo (passed), and
`uv run python benchmarks/cpp_kernels.py` (exit 0). A harmless test-regex escape
warning was corrected and the parity subset rerun. Source compilation passed.
The initial Eigen 3.3 version constraint conflicted with installed Eigen 5's
package policy; resolving the installed Eigen3 target fixed configuration.

Measured checked feedback p50: Python 4.792 us, C++ via ctypes 4.375 us; native-only
amortized mean 3.637 ns. The different boundaries are explicitly separated and
no real-time guarantee or general speedup claim is made. Artifact snapshots:
`docs/experiments/m7_benchmark.json`, `docs/experiments/m7_lipm_cpp.json`.
M7 does not port the full-body QP or remove the M6 disturbance limits.
M8 remains optional and unstarted. No commits, pushes or deployment performed.


## M8 — initial GitHub snapshot (historical)

M8 adds simulated sensor streams, contact-aided error-state estimation, estimated
feedback, Python/C++ parity checks and benchmark runners. Initial tests and
experiments have run, but final benchmark review, derivation review and interview
documentation remain pending. Do not treat M8 as accepted yet. M9 is not started.
The user requested uploading the current project to GitHub during this work.
Generated artifacts, build outputs, environments and simulator logs are excluded.

GitHub preparation checks: `uv run pytest -q` passed **96 tests in 11.20 s**;
`ctest --test-dir build --output-on-failure` passed **9/9 tests**. Restricted
pytest discovery to `tests/` after ignored baseline copies under `artifacts/`
caused duplicate-module collection errors. These checks do not replace the
pending M8 benchmark and mathematical acceptance review.

## M8 validation

Completed for simulated fixed-foot double support. M9 has not started.
The initialization encoder is excluded from correction, diagnostic timeouts
no longer terminate oracle control, and yaw is a wrapped heading difference.
The oracle trace ends at observer failure; completion refers to the plant,
not uninterrupted diagnostic coverage.

```sh
uv sync --frozen
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
ctest --test-dir build --output-on-failure
uv run pytest -q
uv run humanoid-wbc benchmark --scenario estimation --seed 42 --seeds 5 --output artifacts/m8/campaign
uv run python benchmarks/estimator_replay.py
uv run python benchmarks/eskf_kernels.py
uv run humanoid-wbc demo --task stand --estimator eskf --backend cpp
uv run humanoid-wbc demo --task reach --estimator eskf --backend cpp
```

100 Python and 9 native tests passed, including a frozen matrix-exponential
reference and Python/Eigen parity. The 75 simulated trials paired seeds 42–46
across three feedback modes. Values below are means of per-run ESKF RMSEs.

| Scenario | Oracle passes | IMU passes | ESKF passes | Position (mm) | Velocity (mm/s) | Attitude (mrad) |
|---|---:|---:|---:|---:|---:|---:|
| Stand, 10 s | 5/5 | 0/5 | 5/5 | 0.491 | 1.479 | 1.404 |
| Reach, 6 s | 5/5 | 0/5 | 5/5 | 0.536 | 1.876 | 1.412 |
| 5 N torso push for 100 ms, 4 s | 5/5 | 0/5 | 5/5 | 0.584 | 2.276 | 1.399 |
| Pressure absent 1.5–1.8 s | 5/5 | 0/5 | 0/5 | — | — | — |
| IMU absent 1.5–1.6 s | 5/5 | 0/5 | 0/5 | — | — | — |

Pass requires completion, position RMSE below 30 mm, attitude RMSE below
0.05 rad, horizontal foot slip below 20 mm and final reach error below 10 mm
when applicable. IMU-only stopped at the pressure guard except during IMU
outages, when stale inertial data stopped it. Both outage types stopped ESKF.
These 35 incomplete trials are censored, not confirmed falls or successful
recoveries. Truncated errors are not comparable with full-duration RMSE.

In separate 10 s oracle-controlled replay, both filters saw identical packets.
Mean position RMSE was 744 mm inertial-only versus 0.494 mm aided. Mean aided
error rose from 0.417 to 0.698 mm during the 3–4 s pressure outage and ended
at 0.430 mm. Replay permits propagation without a controller watchdog; this
does not demonstrate safe control through an outage. Inspect `replay/comparison.png`
and each campaign trial's `uncertainty.png` under `artifacts/m8/`.

At seed 42 the C++ filter passed 10 s standing and 6 s reaching (3.59 mm
final hand error). Python `EstimatedExperiment(task='reach', trial=i)` for
3,000 steps gave 5.41 and 0.97 mm for targets 1 and 2 respectively.
Median prediction/correction latency was 77.3/41.6 microseconds in Python
and 14.9/24.4 via checked C++ FFI (2,000 calls after 500 warmups, Apple
Silicon). These are kernel timings, not control-loop deadlines.

[Campaign](experiments/m8_campaign.json) · [Replay](experiments/m8_replay.json) ·
[Latency percentiles](experiments/m8_kernels.json) · [Derivation and limitations](math/eskf.md)

## M9 validation

Implemented bounded LQR and sparse receding-horizon CoP control on the same
estimated-state WBC. `uv run pytest -q` passed 104 tests, including analytic
prediction, support containment, saturation, rejected solves and push recovery.
Run `uv run humanoid-wbc benchmark --scenario balance --seed 42 --seeds 5`
to regenerate `artifacts/m9/{trials,summary}.json`. Both controllers completed
standing and 5 N pushes; at 15 N only 3/5 MPC and 1/5 LQR trials recovered.
All 30 N trials stopped at the WBC iteration limit. See [design and measured
limits](math/M9.md) and [summary](experiments/m9_balance.json). M10 not started.

## M10 validation

Implemented estimated-state pose planning, retiming, online target updates,
two-hand coordination and checked braking holds. `uv run pytest -q` passed
113 tests; `ctest --test-dir build --output-on-failure` passed 9/9.
`uv run humanoid-wbc benchmark --scenario motion --seed 42 --seeds 5`
regenerates `artifacts/m10/summary.json`. All 15 commanded reaches completed;
5 unreachable targets were rejected and 5 cancellations held through 5 s.
An early cancellation that removed the hand task hit the WBC iteration cap
at 1.52 s (seed 42); the replacement preserves command derivatives and keeps
the task active. See [design and results](math/M10.md) and
[per-trial evidence](experiments/m10_motion.json). M11 not started.

## M11 validation

Added a bounded horizontal acceleration observer before the constrained WBC
solve. `uv run pytest -q` passed 123 tests and `ctest --test-dir build
--output-on-failure` passed 9/9. Reproduce the 70 held-out trials with
`uv run humanoid-wbc benchmark --scenario disturbance --seed 100 --seeds 5`.
Both modes recovered 33/35 each. Moderate push tracking improved with slightly
higher torque RMS; 15 N survivor settling slowed. See [derivation and
trade-offs](math/M11.md) and [summary](experiments/m11_disturbance.json).
No online parameter identification or hardware deployment. M12 not started.

## M12 standalone runtime — ROS 2 pending

Built the C++17 command gate, replay executable, bounded event FIFO, snapshot
buffer and checked MPC-to-WBC acceleration interface. The MuJoCo adapter uses
native ESKF kernels and a separate planning worker. On macOS, 127 Python
tests and 14 native tests passed. All 14 passed ASan/UBSan and the five
runtime tests passed TSan. Both the two-hand demo and cancellation reached
their expected terminal states. Four of 2,500 physics cycles missed 2 ms in
the recorded two-hand run. [Instructions and limitations](runtime.md) ·
[Timing report](experiments/m12_runtime.json).

No Linux environment, ROS 2 Jazzy, colcon or container runtime was available.
Node, launch, action, middleware cancellation and QoS validation remain
pending. M13 has not started.

## M13 validation

ROS 2 excluded by request. Trained a small CPU residual model and checked
frozen inference parity. All 120 held-out trials recovered. Classical
compensation outperformed learning on mean tracking error in both regimes.
[Training, commands and limitations](math/M13.md).

## M14 simulation release

The release matrix ran 22 groups of 20 episodes, with 346 completed trials,
40 expected guarded stops and 54 other stops. The headless suite passed
131 Python and 14 native tests using a fresh native build. The recorded
push-during-reach run ended with 0.874 mm hand error. See the
[release report](release.md) for commands, confidence intervals, trial
records, CI scope and known failures. ROS 2 excluded by user request.
