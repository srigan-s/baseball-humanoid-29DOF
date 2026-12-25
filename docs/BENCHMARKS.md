# M18–M24 batting

These are the original six-pitch pilot results. See the
[follow-up study](ROBOBATTER.md) for the revised planner on a separate bank.

[Tee result](experiments/m18/summary.json) · [Final trials](experiments/m24/trials.json)
· [All metrics and intervals](experiments/m24/summary.json) · [Commands](math/M18_M24.md)

The tee stroke produced a measured 0.426 m/s forward bat velocity and
0.438 m/s ball exit. The G1 returned to ready 1.304 simulated seconds
after contact. The final comparison used seeds 40000–40005 with the
same six unseen level-eight lob conditions per controller.

| System | Active contact | Fair landing | Passed (Wilson 95%) | Mean absolute timing error | Forward exit | Controller p50/p95/p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 6/6 | 5/6 | 4/6 (30–90%) | 54.3 ms | 0.851 m/s | 1.51/1.75/2.00 |
| Predictive | 5/6 | 5/6 | 5/6 (44–97%) | 9.7 ms | 0.484 m/s | 1.51/1.84/3.00 |
| MPC | 5/6 | 5/6 | 5/6 (44–97%) | 9.9 ms | 0.472 m/s | 1.72/2.20/2.97 |
| MPC + PPO | 5/6 | 5/6 | 5/6 (44–97%) | 10.1 ms | 0.470 m/s | 1.72/2.15/2.71 |

Timing and exit means condition on active barrel contact. A fair first
landing is independent of grip retention. No measured falls, arm-limit
or torque-command violations. No 10 ms overruns in 6,960 timed control
calls in the recorded run; an earlier run missed one. Wall time includes
state copy, FK, IK, balance and WBC, not physics, filtering, intercept
search, policy inference, logging or rendering. Not hard real time.
The estimates overlap widely; PPO did not improve pass rate or timing.
Do not interpret the large downward component of exit speed as useful
forward power. See [failure analysis](FAILURE_ANALYSIS.md).

# M17 two-hand manipulation

[Physical grip summary](experiments/m17/summary.json) · [Reproduction](math/M17.md).
Both hands maintained pad contact over 6,000 samples at 1 kHz. Mean
upward loads were 3.90 and 4.93 N, together matching the 0.90 kg bat's
weight. Minimum summed normal forces were 31.04 and 30.81 N. Worst
grasp error 0.76 mm / 0.00118 rad, bat error 3.03 mm / 0.0201 rad,
peak arm speed 0.301 rad/s, peak motor command 32.1% of limit.
Opening both hands after 0.4 s gave zero pad forces and a 0.443 m
drop in 0.3 s. This is a simulated gripper, not hardware validation.

### Historical rigid-wrist baseline (superseded)

One deterministic six-second sequence per gain setting, sampled every
2 ms of simulated time. These are peaks, not averages over random trials.

| Hand task gains (P/D) | Bat origin | Bat angle | Right grip | Relative angle |
|---|---:|---:|---:|---:|
| 400/40 (existing baseline) | 3.45 mm | 0.0135 rad | 5.73 mm | 0.1341 rad |
| 1600/80 (grip only) | 1.48 mm | 0.0071 rad | 1.98 mm | 0.0413 rad |

The second run met the 5 mm and 0.05 rad gates for both poses. The
bat moved 67.82 mm from ready and returned within 0.59 mm. Spacing
was 128.78–130.92 mm. Peak arm speed was 0.303 rad/s (limit 1.5);
minimum arm joint margin 0.728 rad. Peak command was 48.7% of its
motor limit and peak horizontal foot slip was 0.71 mm. All eight
foot contacts persisted. No external support or ball impact was applied.

# M16 pitch tracking

[Recorded summary](experiments/m16/summary.json) · [Reproduction and definitions](math/M16.md).
50 paired gravity-only MuJoCo pitches, seeds 16000–16049, forecast at
100 ms simulated time. Errors are RMSE. Latency is wall-clock time for
the crossing query only, including covariance for filters, not sensor
generation, filter updates, rendering or simulation.

| Conditions | Method | Position mm | Velocity m/s | Time ms | Plate YZ mm | Forecasts | p50/p95/p99 µs |
|---|---|---:|---:|---:|---:|---:|---:|
| Nominal | Raw | 17.3 | 2.494 | 37.94 | 482.8 | 50 | 1.75/2.67/4.02 |
| Nominal | Constant velocity | 60.4 | 1.067 | 2.26 | 275.4 | 50 | 15.17/19.09/22.62 |
| Nominal | Ballistic KF | 9.8 | 0.607 | 2.25 | 28.3 | 50 | 14.88/17.38/19.42 |
| Nominal | Stereo EKF | 12.0 | 0.692 | 1.16 | 40.2 | 50 | 15.08/16.61/19.41 |
| Degraded | Raw | 120.7 | 12.333 | 72.55 | 241.5 | 47 | 1.71/2.17/2.40 |
| Degraded | Constant velocity | 60.6 | 1.085 | 3.74 | 294.2 | 50 | 14.83/16.58/22.07 |
| Degraded | Ballistic KF | 11.6 | 0.614 | 3.73 | 39.2 | 50 | 14.75/16.07/18.88 |
| Degraded | Stereo EKF | 14.4 | 0.702 | 1.88 | 62.9 | 50 | 15.00/16.67/20.69 |

Both gravity-aware filters accepted all 1,399 nominal frames and rejected
50 degraded frames each, with 203 missing. Degraded marginal two-sigma
coverage (time, Y, Z) was (48, 50, 50) for position and (49, 48, 50) for
stereo out of 50. These are small-sample counts, not joint confidence or
real-time guarantees. See [failures](FAILURE_ANALYSIS.md#m16-tracking).

# M15 baseball physics

[Five headless trials](experiments/m15/summary.json) · [24 impacts](experiments/m15/sweep.json)
· [Setup and reproduction](math/M15.md). Same CPU environment as M14.

The stationary ball's maximum height error over 0.4 simulated seconds
was below 0.1 µm. Three randomized pitches (42–44) deviated from the
gravity-only analytic solution by at most 0.083 mm through the nominal
plate time. The default fixture touched the barrel to the ball at 18.70 ms,
separated at 18.95 ms and produced 12.781 m/s exit speed. Peak penetration
was 0.560 mm. Combined kinetic energy at separation was 84.8% of the
initial bat energy. These are simulation values, not empirical calibration.

| Initial pivot speed magnitude (rad/s) | 100 µs | 50 µs default | 25 µs | 12.5 µs reference |
|---|---:|---:|---:|---:|
| 8 | 8.394 | 6.637 | 6.419 | 6.356 |
| 16 | 11.639 | 12.781 | 12.479 | 12.702 |
| 24 | 21.541 | 18.830 | 19.511 | 19.331 |

Values are exit speed in m/s. Solver caps of 10 and 50 iterations gave
identical results for each cell; these are paired numerical probes, not
independent trials. All 24 had one completed barrel contact, forward exit,
positive combined kinetic energy below the initial energy and penetration
below 5% of radius (1.83 mm; observed maximum 1.129 mm). The speed check
requires less than 5% deviation from the finest 50-iteration result at
50 µs and finer. Worst default error 4.43% or less. The coarse diagnostic
is excluded from that accuracy criterion, not from contact checks. No
observed tunneling in this grid; not a guarantee for other impact phases,
speeds or geometry. Results are not a batting success rate.

## M14 CPU revalidation

**384/440 completed, 40/440 correctly guarded, 16/440 failed** after
the [two baseline fixes](FAILURE_ANALYSIS.md). This is not a batting
benchmark. The [original release](release.md) is a separate historical
run (346/40/54), not the fresh before measurement (347/40/53).

## Environment and reproduction

Baseline `85a746cb837d9f316d0b95a834773d4b08af257b`, macOS 26.6.2 arm64,
10 logical CPUs. Python 3.11.16, uv 0.14.0, MuJoCo 4.2.0, NumPy 2.4.6,
SciPy 1.17.1, OSQP 1.1.3, Matplotlib 3.11.2, PyYAML 6.0.5, pytest 9.2.0.
CMake 4.5.1, Apple Clang 21.0.0, C++17, Eigen 5.0.1, GoogleTest 1.18.0.
Lock check and frozen sync dry run required no changes. Pinned [Menagerie
G1](../assets/provenance.md), BSD-3-Clause; asset integrity tested.
No additional dependencies. PyTorch was used for historical offline M13
training, not required here. No CUDA, GPU training, ROS 2, Gymnasium,
Stable-Baselines3 or ONNX deployment in this baseline.

Run from a source checkout. Keep separate output directories per revision;
the full release runner writes `artifacts/m14` on each invocation.

```sh
uv lock --check
uv sync --frozen
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --clean-first -j 3
ctest --test-dir build --output-on-failure
uv run --frozen pytest -q -ra
for task in stand reach; do
  uv run --frozen humanoid-wbc demo --task "$task" --output "artifacts/check/demo-$task"
  for backend in python cpp; do
    uv run --frozen humanoid-wbc demo --task "$task" --estimator eskf --backend "$backend" --output "artifacts/check/$task-$backend"
  done
done
uv run --frozen humanoid-wbc benchmark --scenario balance --seed 42 --seeds 2 --output artifacts/check/balance
uv run --frozen python benchmarks/paired_motion.py
for scenario in stand both cancel; do
  uv run --frozen python benchmarks/runtime.py --scenario "$scenario" --output "artifacts/check/$scenario"
done
uv run --frozen python benchmarks/release.py
```

For the original code use the new robot-only diagnostic alongside it
(the before snapshot excludes the two additional post-fix poses). Moving
and cancellation checks call `humanoid_wbc.tasks.motion.run_motion` at
seed 42. Keep runtime errors even if no summary is emitted. Run profiles
apart from the matrix. Other diagnostics overlapped matrix computation;
their timing is not isolated. Matrix workers run four at a time, then
cancellation runs serially. Scheduling is not seeded.

| Evidence | Before | After |
|---|---|---|
| All 440 rows | [JSONL](experiments/m14-audit/baseline/trials.jsonl) | [JSONL](experiments/m14-audit/after/trials.jsonl) |
| Config hashes, group counts, Wilson intervals | [JSON](experiments/m14-audit/baseline/summary.json) | [JSON](experiments/m14-audit/after/summary.json) |
| Stand, reach, estimation, balance and runtime | [JSON](experiments/m14-audit/baseline/checks.json) | [JSON](experiments/m14-audit/after/checks.json) |
| Replanning | [JSON](experiments/m14-audit/baseline/motion.json) | [JSON](experiments/m14-audit/after/motion.json) |
| Paired hand probes | [JSON](experiments/m14-audit/baseline/paired.json) | [JSON](experiments/m14-audit/after/paired.json) |
| pytest / CTest | 131 passed / 14 passed | 133 passed / 14 passed |

## Paired results

[Release criteria](../configs/release.json) unchanged. Twenty attempts per
group, seeds 42–46 and 500–514. Each scenario/mode/seed appears exactly
once per run. Former holdout seeds have now been inspected for diagnosis;
this is regression evidence, not a new independent generalization test.

| Scenario | Groups | Before | After |
|---|---:|---:|---:|
| Stand: oracle, Python ESKF, native ESKF | 3 | 20/20 each | 20/20 each |
| Stand: IMU only | 1 | 6/20 | 6/20 |
| Three estimated left reaches | 3 | 19/20 each | 20/20 each |
| 5 N, four cardinal directions, LQR and MPC | 8 | 20/20 each | 20/20 each |
| 15 N forward, LQR | 1 | 0/20 | 20/20 |
| 15 N forward, MPC | 1 | 9/20 | 20/20 |
| Doubled IMU noise and initial bias spread | 1 | 18/20 | 20/20 |
| Payload | 1 | 20/20 | 20/20 |
| IMU outage, one-iteration solver | 2 | 20/20 each aborted correctly | 20/20 each aborted correctly |
| Async cancellation | 1 | 17/20 | 18/20 |

Marginal 95% Wilson intervals: 20/20 [83.9%, 100%], 18/20 [69.9%, 97.2%],
6/20 [14.5%, 51.9%]. Reused seeds are not independent replicates across
groups. The 40 aborts require the expected error and zero controls. In both
runs all full-duration trials passed, no fall threshold was observed before
termination and command excess was zero. Maximum accepted mixed-unit QP
residual fell from 1.75e-5 to 4.17e-6 (limit 0.005). Maximum completed-trial
slip after fixes: 0.649 mm or less. See [scoring](release.md#scoring-and-failure-interpretation).

**Separate targeted checks.** Three 10 s floating-torque stands at waist
pitch offsets 0 and ±0.02 rad passed without welds or applied support.
After fixes each foot retained four contacts and at least 152.89 N sampled
load; peak slip 1.201 mm or less. Six-second integrated reach errors were
3.59, 5.45 and 1.12 mm (posture only: 19.77, 27.35 and 5.78 mm; fixed:
1.46, 1.48 and 1.77 mm). Both ESKF backends at seed 42 gave 0.531 mm
base position RMSE standing and 0.583 mm reaching, 3.59 mm final hand
error. These longer demos differ from the matrix's 3 s stand and 5 s
reaches, whose corrected mean endpoint errors were 3.94, 6.05 and 1.03 mm.

## Wall-clock latency, not a real-time guarantee

Unpaced seed 42, milliseconds. Control measures command computation
including WBC, not just OSQP; excludes the initialization slot. Dispatch
starts at tick entry. Physics cycle includes the simulation step. Counts
use each boundary's budget, not elapsed simulated time.

| Corrected boundary | p50 | p95 | p99 | Max | Misses / samples |
|---|---:|---:|---:|---:|---:|
| Stand control, 10 ms | 0.780 | 0.925 | 1.014 | 1.185 | 0/499 |
| Stand dispatch, 2 ms | 0.133 | 0.998 | 1.092 | 7.287 | 1/2495 |
| Stand cycle, 2 ms | 0.175 | 1.041 | 1.136 | 7.366 | 1/2500 |
| Two-hand control, instrumented, 10 ms | 1.015 | 1.168 | 1.200 | 1.644 | 0/499 |
| Two-hand dispatch, instrumented, 2 ms | 0.130 | 1.204 | 1.324 | 7.228 | 2/2495 |
| Two-hand cycle, instrumented, 2 ms | 0.170 | 1.246 | 1.367 | 7.299 | 4/2500 |
| Cancel control, instrumented, 10 ms | 0.942 | 1.123 | 1.204 | 3.221 | 0/499 |
| Cancel cycle, instrumented, 2 ms | 0.168 | 1.211 | 1.316 | 4.080 | 3/2500 |

Standing throughput 2,741 before vs 2,764 ticks/s after; before control
p50/p95/p99 0.809/0.940/0.979 ms. **Both ordinary motion profiles stopped
on command expiry before and after**. Instrumented rows are separate
diagnostics, not replacements: same `RuntimeExperiment` loop with a
`gc.callbacks` generation-2 timestamp observer, both then cancel in one
process. OSQP-reported MPC solve p50/p95/p99 for the separate 5 N random
heading check: 0.057/0.109/0.120 ms (200 solves); this excludes setup,
feedback and WBC. Accepted grid plans under load: 12.05/14.92/15.08 ms
(19 plans). Planning cannot be assumed to fit one command period.
