# Controller mathematics and interview guide

This index connects the existing derivations to the M14 audit. All velocities
and forces are SI; generalized position includes a unit quaternion, so a
36-coordinate configuration has a **35-dimensional tangent**, not 36 rates.

| Problem and derivation | Interface and numerical issue | Interview question |
|---|---|---|
| [FK, Jacobians, IK, PD, LQR](math/M0_M2.md) | World twist `J v` (6), wrench `J^T F` (35); use manifold differences and damping near singularities. | Why is a generalized wrench not a motor command? |
| [Static allocation and inverse dynamics](math/M4.md) | Eight 3D corner forces map to a six-axis net wrench. M3 uses exact static balance; M4 jointly solves 35 accelerations, 29 torques and 24 forces. | Why keep eight force variables but only two six-axis foot velocity constraints? |
| [Reach and disturbances](math/M5_M6.md) | Position error (3) drives a soft acceleration task; Cartesian accuracy competes with balance. | Why does a stopped trial not prove recovery? |
| [Native parity](math/M7.md) and [ESKF](math/eskf.md) | Body rotation error uses three local coordinates; fixed-foot updates cannot independently observe global yaw. | What changes when an anchor slips? |
| [LIPM MPC](math/M9.md) | Four planar states, two CoP inputs per stage, 20 stages. Exact discretization, sparse reuse, independent feasibility check and bounded fallback. | Why can a feasible plan still lose contact? |
| [Paired pose planning](math/M10.md) | Two six-axis tasks, not a closed chain. Bound derivatives and check sampled geometry. | How do you preserve orientation through a replan? |
| [Observer](math/M11.md) and [residual](math/M13.md) | Two horizontal corrections before the constrained solve; noise and out-of-distribution inputs limit inference. | Why not add a torque after optimization? |
| [Baseball physics](math/M15.md) | Seeded 3D velocity, free sphere and one-axis bat. Compare ballistic error and energy across contact timesteps. | Why can every collision be detected while exit speed is wrong? |
| [Ball tracking](math/M16.md) | Six world states, three positions or pixels; propagate covariance through the crossing time. | Why is vertical error correlated with arrival time? |
| [Two-hand grip](math/M17.md) | Two 6D hand twists, 14 arm increments and six relative constraints. | Why transport the lower hand's twist before subtracting it? |
| [Batting and residual learning](math/M18_M24.md) | Three candidate crossings, 94 measured/estimated features and five bounded residuals. | Why can a physical contact still be a failed trial? |

For a rotation reference `R0`, the interpolant is `Exp(phi) R0`. Thus
`phi_end = Log(R_goal R0^T)`. On interruption `R0` is the previous command,
not the measured hand. Mixing those frames leaves a terminal error even if
the interpolant is evaluated exactly. Keeping the old command and its first
two derivatives at the splice avoids a step in desired twist or acceleration.

**Cost model.** A dense Kalman covariance propagation scales cubically in
error dimension; small fixed dimensions favor Eigen. Damped IK repeats a
small linear solve per iteration; path screening scales with samples times
arms and collision pairs. A dense factorization of a dimension `n` KKT
system costs order `n^3` and quadratic storage; actual sparse OSQP work
depends on fill, refactorization and iteration count. M9 reuses sparsity;
WBC rebuilds the problem per command. Neither asymptotics nor average
throughput bounds tail latency. [Timing and evidence](BENCHMARKS.md).
