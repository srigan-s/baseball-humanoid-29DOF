# RoboBatter readiness at M14

**Decision: ready for a separate physics study after review, not ready for
dynamic batting.** The G1 can balance unsupported and track two slow hand
poses. Neither a close two-hand grip nor a fast, loaded swing has been
demonstrated. No bat, ball, launcher, baseball policy or impact model was
added. All results are CPU simulation.

READY means demonstrated only in the stated envelope; PARTIAL means a
subset works; BLOCKED names a missing prerequisite; UNVERIFIED means the
available measurement does not answer the question.

| Capability | Status | Measurement or code evidence | Interpretation / missing check |
|---|---|---|---|
| Arm, wrist, torso and hip axes | READY | Compiled model: 7 per arm including 3 wrist, 3 waist, 3 per hip. | Available axes, not independent motion under planted-foot constraints. Rubber hands have no finger joints. |
| Bimanual reachable workspace | PARTIAL | 19/36 sampled requests planned; three distinct targets executed. | Fixed initial separation, sparse samples, no close-grip map. |
| Motor torque enforcement | READY | 29 bounded torque motors; zero command excess in 440 corrected trials. Maximum measured actuator utilization 12.1% across ten unloaded motions. | Simulation limits only; no continuous thermal rating or impact headroom established. |
| Joint travel, velocity and acceleration | PARTIAL | Planner screens arm paths; no measured travel violation during the ten motion windows. | No hard full-body rate, acceleration or predictive travel constraints in WBC. Hardware rate limits UNVERIFIED. |
| Added mass | PARTIAL | 20/20 torso payload trials completed. Mean horizontal CoM RMSE 0.644 mm vs 0.614 mm nominal ESKF. | Plant-only mass at torso inertial origin, not distal loading. |
| Added off-axis rotational inertia | UNVERIFIED | M11 payload adds 0.1–0.5 kg with no inertia change. M6 torso mismatch is not a hand-held object. | Need matched inertial parameters, gravity moment and wrist loading during motion. |
| Stability under rapid upper-body changes | UNVERIFIED | All short commands were slowed; smallest executed plan duration 1.882 s. | No high-speed evidence. Even the slow holds did not consistently restore nominal CoM. |
| Simultaneous position and orientation tracking | READY | All ten slow two-hand runs met 10 mm and 0.05 rad endpoint tolerances per hand. | Applies to these unloaded targets only. |
| Shared rigid object | BLOCKED | Right goal derived from left pose; two soft tasks, no object inertia, coupled constraint or load sharing. Relative drift reached 11.03 mm. | Two successful hand endpoints do not enforce a grasp throughout motion. |
| Centroidal angular momentum prediction | BLOCKED | M9 predicts planar CoM position/velocity and CoP only. | No momentum state or planned contact moments for a rotating trunk. |
| Execution latency | PARTIAL | Two-hand command p99 1.200 ms in a separate instrumented run; two release cancellations expired. | No end-to-end perception-to-impact measurements or deadline guarantee. |

## Robot-only measurements

[Joint inventory, full grid and traces of outcomes](experiments/m14-audit/after/paired.json)
· [before fixes](experiments/m14-audit/baseline/paired.json)
· [controller and runtime results](BENCHMARKS.md)

The free joint contributes 7 coordinates and 6 velocities, **not** motors.
The remaining six axes outside the groups below are two knees and four
ankles. Joint travel in radians and symmetric torque magnitude in Nm from
the compiled floating-torque variant:

| Axis | Left / common range | Right if different | Nm |
|---|---|---|---:|
| Shoulder pitch | -3.0892 to 2.6704 | | 25 |
| Shoulder roll | -1.5882 to 2.2515 | -2.2515 to 1.5882 | 25 |
| Shoulder yaw | -2.618 to 2.618 | | 25 |
| Elbow | -1.0472 to 2.0944 | | 25 |
| Wrist roll | -1.97222 to 1.97222 | | 25 |
| Wrist pitch, yaw each | -1.61443 to 1.61443 | | 5 |
| Waist yaw | -2.618 to 2.618 | | 88 |
| Waist roll, pitch each | -0.52 to 0.52 | | 50 |
| Hip pitch | -2.5307 to 2.8798 | | 88 |
| Hip roll | -0.5236 to 2.9671 | -2.9671 to 0.5236 | 139 |
| Hip yaw | -2.7576 to 2.7576 | | 88 |

`control/motion.py` defaults: arm reference 1.5 rad/s and 4 rad/s²;
hand translation 0.15 m/s and 0.5 m/s²; rotation 1 rad/s and 3 rad/s².
These retiming rules are not actuator specifications.

**Planning screen.** Run `uv run --frozen python benchmarks/paired_motion.py`.
At tick 250 with seed 700, independently request left-hand offsets from the
nominal stance in world X {-50, 25, 100, 200} mm, Z {-50, 12, 80} mm,
unchanged Y, world Y rotation {-0.10, 0.02, 0.10} rad. Keep the initial
right-in-left transform (about 476 mm between sites). Each request starts
with 2 s duration. The same 19 passed before and after; 15 IK rejections,
two near singularities. Minimum accepted sampled clearance 12.47 mm.
IK nonconvergence is not proof of geometric impossibility. The 51-sample
posture screen is not continuous swept-volume validation.

**Execution.** Two seeds (700, 701), same +25/+12 mm and +0.02 rad goal.
Five simulated seconds each, goal at 0.5 s. World pose errors use Euclidean
distance and rotation-log norm. Hand, relative pose and balance sampled at
100 Hz after submission; motor and joint peaks at 500 Hz. No supports.

| Requested duration (s) | 2 | 1 | 0.5 | 0.25 |
|---|---:|---:|---:|---:|
| Planned duration (s), both seeds | 2 | 1.960 | 1.921 | 1.882 |

Across eight corrected runs: worst per-hand tracking RMSE 5.63 mm and
0.0234 rad, peak relative error 6.18 mm and 0.0241 rad (rounded up).
Peak hand speed 0.0298 m/s or less. Peak slip 0.468 mm, minimum sampled
foot load 161.9 N, peak pelvis tilt 0.0388 rad. Peak horizontal CoM offset
23.1 mm. **0/8** met the separate nominal CoM settling screen (5 mm and
10 mm/s over the last 0.5 s) both before and after. The hands were still
holding a displaced pose, not commanded back to ready.

Two additional corrected seed-700 checks at Z +12 mm: X -50 mm with
+0.10 rad settled, but relative translation drift reached 11.03 mm; X
+100 mm with +0.02 rad took 3.92 s after retiming and did not settle.
Across all ten the largest joint speed and acceleration were 0.3462 rad/s
and 1.268 rad/s² or less. These are maxima observed, not available maxima.

## Engineering assessment, not measured batting performance

- **Inertia and grip:** for a static horizontal 0.5 kg point load 0.4 m
  from one wrist, gravity alone would require about 1.96 Nm before arm
  weight, load sharing or acceleration. This illustrative calculation is
  not a tested payload. Angular acceleration adds inertia-dependent torque.
- **Balance:** the constant-height LIPM omits changing vertical acceleration
  and centroidal angular momentum rate. Full inverse dynamics includes body
  inertia at the current tick; it does not predict how later rotation or
  impact will exhaust available ground moment. Validate momentum and support
  margins before choosing a more expensive predictor.
- **Timing:** an illustrative 10 mm error budget at 5 m/s relative speed
  allows 2 ms of uncompensated timing error; at 10 m/s it allows 1 ms.
  Neither speed is a demonstrated requirement. A 10 ms command interval,
  40 ms balance interval and asynchronous planning require timestamped
  prediction and interpolation, not just a fast median solve. The 2 ms
  physics step also needs independent impact-convergence testing.

## Minimum changes by stage (proposals only)

1. **M15 physics first.** Compose a separate scene without editing the
   [vendor model](../assets/provenance.md). Isolate free-object indices,
   robot state extraction, contact masks and robot-only mass/CoM queries.
   Specify bat geometry, mass and inertia, ball contact parameters, tee,
   launcher, strike zone and target frames. Start with seeded gravity-only
   trajectories and analytic checks. Sweep timestep and solver parameters
   for penetration, tunneling, impulse and outgoing speed. Preserve controller
   rates and revisit fixed tick assumptions if substepping. Defer drag/spin.
2. **Stationary tee.** Define object and hand frames; include object inertia
   in plant and controller. Start with one attachment and a coordinated
   second hand, not two competing welds. Add coupled constrained IK, joint
   feasibility, clearance checks and nonzero contact velocity through a
   smooth trajectory. Require actual collision, bounded grip drift and
   unsupported recovery to ready, not just hand-task success.
3. **Slow pitch.** Add a separate timestamped six-state ballistic filter,
   noisy observations, uncertainty propagation, gated updates and feasible
   intercept search with a no-swing decision. Measure observation-to-command
   delay, compare against fixed timing and keep truth out of feedback.
4. **Dynamic full body.** Coordinate waist, hips, knees and ankles; enforce
   predicted joint limits, estimate contact margins and log angular momentum.
   Add momentum-aware prediction if LIPM fails validated speed sweeps.
   Establish repeatable dispatch and recovery before bounded residual
   learning. Keep the classical baseline, all actuator guards and independent
   evaluation banks. No hardware or sim-to-real claim.
