# M18–M24

Use a small upright barrel arc and tall tee to exercise the contact
chain before attempting regulation swing geometry. Keep the free bat,
foot guards, motor limits and a fixed-timing comparator. Replan until
commitment rather than jumping references mid-stroke. Use a bounded
one-decision PPO policy, not learned torque commands. Keep coaching
offline and compare with the same unchanged MPC and held-out launches.
Reuse the existing C++ CoM path; no new native port is justified by
the measured solve times alone. [Scope and math](math/M18_M24.md).

# M17 grip decisions

The stock open rubber meshes could not hold a bat. Replace them only in
the grip scene with opposed compliant fingers, not a second weld. A free
joint makes grasp loss observable. Hard linearized closure belongs
in the nominal IK; soft hand tasks in the WBC leave dynamics, foot contact
and torque limits hard. Measure the resulting physical tracking error
independently. [Derivation and limitations](math/M17.md).

# M16 tracking decisions

Use a linear KF for known gravity and an EKF only for nonlinear pixel
projection. Updating in pixel space avoids treating triangulated depth
as isotropic position noise. Keep a zero-gravity prediction baseline and
score all methods at a fixed elapsed time, not a truth-derived time
before impact. [Model and alternatives](math/M16.md).

# M15 physics decisions

Use an unpowered pivot with a prescribed **initial** angular rate rather
than a scripted bat path or ball impulse. An unconstrained free bat would
drop under gravity; welding it to a wrist would prematurely assume a grip.
Keep the pitch lane beside the G1 and its coordinates outside the controller.
Use a frictionless tee support, a frictional barrel and a locally refined
physics timestep. [Evidence and alternatives](math/M15.md).

## M14 revalidation decisions

- **Use the existing controller and CPU plant.** Preserve the vendor hash,
  torque mapping, seeds, estimator, solver tolerances, iteration cap and
  watchdogs. Compare changes on identical scenarios. Do not replace failed
  runs with retries or equate static IK with a performed motion.
- **Constrain rigid-foot motion, distribute force at corners.** The previous
  24 acceleration rows had only 12 independent directions and inconsistent
  right-hand sides at nonzero rotation. Use two spatial Jacobians instead
  of raising the iteration cap, softening contact or deleting force points.
  [Derivation](math/M4.md) and [failure evidence](FAILURE_ANALYSIS.md).
- **Rebase orientation consistently.** Preserve the previous command at
  interruption but express the endpoint in that same frame. Starting at
  the measured pose instead would introduce a discontinuity under lag.
- **Measure capabilities separately.** Time solver, control, dispatch and
  simulation boundaries separately. Score planner acceptance, executed pose,
  double support and settling independently. The robot-only probes do not
  change reference limits, close a grasp or synthesize impact.
- **Keep future estimation separate.** [Pioneer's badminton study](https://pioneerhumanoid.ca/blog/badminton-bimanual-rl/)
  uses noisy position filtering, trajectory previews with uncertainty, a
  bounded decision window, teacher PPO, distillation, student fine-tuning
  and separate evaluation shots. It selects one arm on a stationary rig;
  neither its critic-based arm choice nor its success rates transfer to a
  shared implement. For later work start with ballistic filtering, a
  feasibility-based no-swing option and matched held-out pitches. Only
  consider bounded reference residuals after a working classical baseline.
  No learning agent belongs in the actuator path.
