# M14 failure analysis

## Confirmed and corrected

**Foot acceleration inconsistency.** All three seed-503 reaches stopped at
0.020 simulated seconds, before hand motion began. The original 24 corner
equations had rank 12; at the failed update the least-squares residual norm
was 3.57e-5 m/s² even without torque or friction constraints. A single
0.05 rad/s ankle-roll input independently reproduced the iteration failure.
Four points on a rotating foot cannot all have acceleration proportional
to negative point velocity: the required radial acceleration is missing.
The [rigid-foot formulation](math/M4.md) damps six independent twist
components per foot while retaining all eight force points. No iteration,
friction, torque or residual limit changed. The regression checks angular
damping and the force pyramid; the three reaches, two noise failures and
31 forward 15 N stops now pass. This is not proof that all pushes recover.

**Rotation replan.** `HandPath` used the previous command as its rotation
origin but computed the endpoint relative to the measured rotation.
With lag, even exact polynomial evaluation missed the requested rotation
(maximum matrix entry error 0.01999 in the new test). Using one origin
passes the 1e-10 absolute-tolerance endpoint check. This fixes the
reference, not plant tracking: seed-42 moving final position improved
1.58 to 1.36 mm but angle worsened 0.0194 to 0.0329 rad, still within
0.05 rad. Cancellation is a hold, not completion of the old goal.

## Remaining limits

- IMU-only standing still stopped 14/20 times, now all at the pressure
  guard. Before: 12 pressure stops, one iteration limit, one inaccurate
  solve. This deliberately weak ablation is not normal feedback.
- Async cancellation expired on seeds 42, 504, 509 before and 42, 508
  after. Corrected stops at ticks 335 and 581 predate the cancellation
  request at tick 750. Standalone two-hand profiles expired at tick 559
  both times; standalone cancellation expired at 562 then 564. A separate
  timed diagnostic saw a 7.05 ms full Python collection at tick 559.
  That can consume much of the 10 ms hold budget but does not establish
  causality for every stop. Additional GC-observed runs completed; they do
  not erase the failures. No watchdog extension or GC disabling. Profile
  allocations and scheduling before moving more work to a native loop.
- The independent random-heading check (42, 43; 4 s) recovered 2/2 at
  5 N, 1/2 at 15 N and 0/2 at 30 N for **each** controller after fixes.
  Stops were pressure losses despite 583/583 feasible MPC solves across
  all four magnitudes including nominal. The 15 N forward result does not
  extend to all headings. No post-stop fall inference.
- Two posture-only reach misses persist. Soft paired holds did not
  consistently return CoM to its nominal neighborhood. See the
  [readiness assessment](BASEBALL_READINESS.md) before increasing demands.

All counts and negative outcomes: [paired evidence](BENCHMARKS.md).
