# M20–M24

The following observations describe the original pilot. The
[technical notes](ROBOBATTER_TECHNICAL.md#two-failures-that-more-training-didnt-fix)
trace both Level 3 failures.

- On unseen seeds 40003 and 40005 the fixed controller made contact but
  one hand briefly lost normal load. Small pose errors alone would have
  hidden these failures. No fall was observed; a guard stop is not a
  successful recovery.
- All adaptive systems declined 40005. The stationary taper still touched
  the ball at 1.085 s. This is not a successful strike. Initially the
  scorer included motion after that collision, producing about 9.44 m
  position RMSE on this pitch. Free-flight scoring now ends at the first
  collision of any kind; the tracker still receives sensor samples only.
- The M21 training run lost double support once; both validation policies
  stopped on seed 11001. L3 promotion failed. The L8 bank is a stress test
  of the original pilot, not evidence the policy completed the curriculum.
- The optional coach's checkpoint switch and short additional training
  tied the fixed selector. Two validation trials cannot establish benefit.
- One desktop run missed an MPC deadline. Native window startup also
  failed intermittently before later successful runs; neither is evidence
  of a deterministic control or rendering guarantee.

# M19

The original M16 acceleration PSD was too uncertain for long, slow
gravity-only lobs. A stationary bat could register incidental contact;
the scorer now requires a swing. A 25 mm lateral windup lost a foot
corner (seed 43, 0.542 s). Restrict the stroke to 12 mm lateral travel
and screen reach, clearance, speed, acceleration and support before
committing. The lower PSD is specific to this drag-free experiment.

# M18

Adding 30 mm knob travel to a 0.65 s angular stroke violated the
constrained IK residual at 1.38 s. Removing translation succeeded
without relaxing joint guards. The tee supports only the ball; it is
not a post-impact obstruction. The 4 ms soft ball contact at 1 ms
steps is for slow strokes, not the M15 high-speed validation envelope.

# M17 grip

The original site errors missed an open-hand visual mesh and no physical
load at the right hand. A free-bat prototype with gains 1600/80 kept
contact but exceeded 8 mm peak position error. The new 4900/140 gains
pass the slow-motion gates; both loads and an open-finger drop are tested.

### Historical wrist attachment

The original hand gains kept the bat within tolerance but failed the
right-hand test: 5.73 mm and 0.1341 rad peak error. Accurate nominal IK
does not imply accurate tracking under loaded torque dynamics. Increasing
the paired task gains only in this scene reduced both errors without
changing the torque or support guards. This result does not establish
stability under impact, delayed sensing or faster commands. Neither
force sharing nor finger slip can be inferred from pose error.

# M16 tracking

- Removing gravity caused 363 nominal measurement rejections and zero
  vertical two-sigma coverage in 50 forecasts. Increasing the innovation
  threshold alone would not restore the missing vertical acceleration.
- Raw degraded forecasts failed on three pitches. Their lower conditional
  RMSE than nominal is not evidence that dropout helps: missing frames
  change the differencing interval and which forecasts survive.
- Stereo depth is along world Y. Small disparity errors amplify lateral
  uncertainty, even when timing is accurate. The degraded stereo plate
  RMSE was 62.9 mm versus 39.2 mm for direct position sensing.
  Neither filter models post-impact flight or identifies a new pitch.

# M15 physics

- An initial centerline launch struck the standing G1 after the plate
  (seed 42, 0.249 s) and lost support at 0.290 s. The test lane now sits
  0.65 m to the side. Default pitch tests stop at the nominal plate time,
  not after arbitrary downstream collisions.
- With a frictional tee, default contact produced an upward exit component
  of 1.87 m/s at 50 µs versus 0.32 m/s at 12.5 µs. With a frictionless
  support and unchanged barrel friction the 50 µs vertical component is
  below 0.000001 m/s. This isolates horizontal impact; it does not model
  a flexible commercial tee.
- At 100 µs the slowest impact speed differed by 32.1% from the fine
  reference. More solver iterations did not compensate for discrete contact
  onset. Keep 50 µs or refine further and revalidate for new configurations.

## M14 failure analysis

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
