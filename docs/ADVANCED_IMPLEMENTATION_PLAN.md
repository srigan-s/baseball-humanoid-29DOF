# Humanoid-WBC — advanced implementation plan (M8–M14)
## From Nimble Controls Challenge to an integrated humanoid robotics SWE portfolio

This document continues the existing Humanoid_WBC_Codex_Implementation_Plan.md after M7. It replaces that plan's earlier optional M8 section with a structured sequence of advanced milestones, while preserving M0–M7. Do not restart or rewrite working implementations.

## 1. Objective and definition of done

Build a simulation-first Unitree G1 controller that estimates its floating-base state from realistic sensor signals, predicts balance motion under constraints, executes coordinated hand trajectories, rejects disturbances and runs a tested C++/ROS2 software stack. Keep double-support standing and upper-body motion as the main scope. Walking/stepping and unrestricted locomotion are not required.

The final demo should show a humanoid reaching a Cartesian target with planted feet, receiving a simulated push or payload change, adjusting its balance and continuing or safely aborting its task. Live telemetry should distinguish estimated from true state and show current/predicted CoM, contact forces, tracking error and solver timing.

Prioritize motion controls, motion planning, sensor fusion, real-time-oriented C++ and embedded-style interfaces. Learning-based control is an optional experimental extension, not a prerequisite.

## 2. Codex operating rules

- Read the original plan, AGENTS.md, README and docs/PROGRESS.md; inspect actual repository layout, code, dependencies, test results and Git status.
- Verify M0–M7 are implemented and that a headless baseline can reproduce standing/reaching; do not assume any milestone is complete. If incomplete, document and resolve its prerequisite first.
- Do one milestone at a time. Explain equations, units, frames, interfaces, assumptions and design alternatives before implementation. Ask for review after each milestone.
- Preserve baseline controllers, existing edits and reproducible results. Integrate via existing interfaces rather than creating parallel unused code.
- Use simulator truth only for explicit oracle baselines, simulation sensor generation, labels and benchmark metrics. Do not leak truth into the estimated-state controller.
- No physical robot commands, paid compute or large training jobs without separate approval. No arbitrary LLM access to control channels.
- Never invent measurement results, pass counts, performance gains or publication claims. Log actual numbers and limitations, including failed experiments.
- Make small commits/checkpoints where authorized; update docs/PROGRESS.md with actual commands, tests, plots, changes, blockers and next milestone.

## 3. Platforms and dependency choices

| Layer | Platform | Reason |
|---|---|---|
| Local simulation | MuJoCo CPU, existing Unitree G1 MJCF, uv/Python | Works with simulation-first Mac workflow |
| Estimation | NumPy/SciPy reference; C++17/Eigen production-oriented implementation | Numerical linear algebra, quaternion/SO(3) math, test parity |
| Optimization | Existing OSQP integration; SciPy for discretization | Sparse convex MPC and whole-body QP |
| Motion planning | MuJoCo distance/collision queries, existing IK/QP, polynomial trajectory generator | Minimal stack, measurable geometry constraints |
| Adaptive control | C++/Eigen, Python identification experiments | Observer and parameter estimation |
| Middleware | ROS2 Jazzy on compatible Ubuntu 24.04 Linux, CMake, GTest; existing simulator adapter | Timestamped interfaces, cancellable tasks, diagnostics |
| Optional learned model | PyTorch, small CPU-trained model (GPU only if justified) | Bounded corrections and identification |
| Validation | pytest, GTest, CSV/JSONL, Matplotlib, CI | Repeatable experiments and measured performance |

Do not force ROS2 onto native macOS; use a Linux machine/VM when available. Keep Linux dependency instructions separate from Mac. Pin dependencies and upstream versions; verify actual API and hardware availability.

## 4. Proposed final architecture

    Task goals -> geometric / Cartesian trajectory planner -> task references
                        |                                          |
                        |      EKF estimated body state -----------+
                        |                          |
                        +-----------------> CoM MPC (CoP target / desired CoM acceleration)
                                                   |
                               Hand + posture + balance task references
                                                   |
                                         Whole-body QP / inverse dynamics
                                                   |
                               Optional bounded disturbance/residual correction
                               (inside modeled dynamics or before final constraints)
                                                   |
                                     Validated joint torque command
                                                   |
                                       MuJoCo floating-base G1
                                                   |
                      IMU + joint encoders + contact measurements -> EKF
                                                   |
                                       Telemetry / truth-only evaluation

Use a single monotonic simulation clock for deterministic runs, with explicit wall-clock profiling and separate runtime deadlines. Robot interfaces carry timestamps and sequence numbers. An estimated state and model configuration must be coherent before dynamics computations.

## 5. M8 — Contact-aided floating-base EKF (5–7 development days)

### 8.1 Sensor adapter
- Add named, timestamped synthetic IMU angular velocity and specific force, joint position/velocity and foot-contact signals using the actual model semantics.
- Define IMU-to-pelvis rigid transform; either collocate the IMU with the estimated body origin or model lever-arm acceleration. Document axes, units and gravity conventions.
- Add seeded configurable Gaussian noise, bias random walk, quantization where relevant, asynchronous sampling, delay and dropout. Contact detection should use measured contact force/pressure with thresholds and hysteresis rather than hidden truth in the controller.
- Retain separate read-only oracle interface for evaluation. Test that normal controller cannot accidentally request oracle values.

### 8.2 Error-state EKF reference
- Nominal state: position p, velocity v, orientation quaternion q (world-from-body rotation), gyro bias bg, accel bias ba. Error covariance uses 15-dimensional tangent state [dp,dv,dtheta,dbg,dba]; optionally augment with foot anchor errors if contacts change.
- Propagate: R_dot = R*skew(omega_meas-bg); v_dot = R*(a_meas-ba)+g_world; p_dot=v. Normalize quaternion and use consistent left/right orientation error convention.
- Derive process Jacobian F and noise mapping G in docs/math/eskf.md; discretize covariance, choose process/measurement matrices with units, validate numerical Jacobians.
- Foot contact correction: use encoder FK to predict world foot position p + R*r_foot(q_joint) relative to a known initialization anchor in a local world frame. Optionally add zero-foot-velocity measurement using base twist and joint Jacobian; account for measurement correlation and noise. Never read the true simulated foot pose as a measurement correction.
- Gate contact updates using force confidence, estimated slip velocity and innovation/Mahalanobis threshold; exclude unreliable contacts. If adding/removing contact anchors, propagate anchor covariance and cross-correlations; do not reset covariance arbitrarily.
- Use stable linear solves, Joseph covariance update, orientation error injection and covariance reset consistent with chosen error convention. Verify finite values, symmetry and positive semidefiniteness.
- Global position and yaw are not independently observable from inertial/relative contact sensing alone. Evaluate relative/local-frame position and yaw drift, initialized consistently. No claim of absolute localization without an external reference.
- Reference: Hartley et al., Contact-Aided Invariant Extended Kalman Filtering for Robot State Estimation, https://arxiv.org/abs/1904.09251. An InEKF is optional after a verified ESKF.

### 8.3 Integrate and port
- Feed estimated floating-base pose/velocity and measured joints into a separate controller state adapter. Compute kinematics and dynamics from estimated state, not simulator qpos/qvel.
- Compare oracle feedback, IMU-only integration and contact-aided EKF on identical seeds.
- Implement verified EKF in C++17/Eigen; use fixed-size matrices when reasonable, fixture parity tests and measurements of compute latency.

### Acceptance
- Static level IMU sanity test, bias and gravity tests, known rotations, Jacobians, covariance symmetry/PSD, contact dropout/slip and timestamp ordering tests.
- Demonstrate bounded local-frame drift under reliable planted contacts, document drift during rejected contacts.
- Export base position/velocity RMSE, orientation geodesic error, drift, innovation statistics, failure rate and runtime. Plot uncertainty versus errors; compare actual results rather than assume improvement.
- Re-run M4–M6 baseline standing/reaching with estimated-state feedback. If unstable, diagnose filter/model mismatch before M9.

## 6. M9 — Constrained model predictive balance control (4–6 days)

- Retain LQR as baseline and fallback subject to constraints. Start with the existing linear inverted pendulum model at approximately constant CoM height h.
- Model each horizontal axis: x_ddot = (g/h)(x-p), where p is center of pressure (CoP). Use state [x,y,xdot,ydot] and input [p_x,p_y]. Derive continuous A/B and exact or validated discrete ZOH matrices.
- Form horizon optimization over states and CoP inputs; penalize CoM position/velocity error, CoP reference tracking and changes in CoP; add terminal cost where sensible. Constraints: x_{k+1}=A_d x_k+B_d u_k; CoP in a conservative support polygon H p <= b; optional input slew bounds.
- Begin with a horizon approximately 0.5–1.0 s and 20–50 Hz planning, tune using validation scenarios only. Preserve sparse matrix structure and warm-start OSQP. Record horizon, tolerances, iterations and solve status.
- Apply only first optimal input before replanning. Convert p_cmd to desired CoM acceleration using LIPM; WBC remains responsible for force allocation and torque constraints. Do not describe this MPC as directly optimizing full robot torques or all contact forces.
- Distinguish feasibility from physical stability. Test saturation and rejected solver status. For invalid solutions, use a bounded validated fallback or abort/reset; never reuse unbounded/stale torque commands.
- Stretch: centroidal MPC with explicit momentum/contact forces, only after LIPM MPC passes. Walking/contact switching is a separate project.

### Acceptance
- Validate discrete predictions against analytic/numerical LIPM; verify support-polygon constraints, infeasible input handling and receding-horizon behavior.
- Benchmark LQR versus MPC with same EKF, WBC, plant, disturbances and initial conditions.
- Export CoM RMSE, recovery time, fall rate, peak torso tilt, minimum support margin, QP iterations, feasibility and solve-time p50/p95/p99. Targets set after baseline measurements.
- Demonstrate moderate simulated push recovery without stepping or clearly report fixed-foot limits.

## 7. M10 — Whole-body motion planning and bimanual coordination (4–5 days)

- Introduce typed TaskGoal (target pose, duration, tolerance, arm selection), time-stamped TrajectoryPoint (position/orientation, velocity, acceleration) and cancellation/status contracts.
- Start with joint-space quintic interpolation satisfying initial/final conditions. Add Cartesian quintic position trajectories and SO(3) orientation interpolation with consistent orientation error. Avoid discontinuous angular velocity; retime to configured velocity/acceleration limits.
- Use existing damped IK and constrained QP to evaluate reachable poses, singularity proximity and joint bounds. Generate feasible task acceleration references, not direct conflicting joint commands.
- Add conservative collision geometry and distance checks for arms, torso and scene. Check interpolated samples between waypoints; explain discretization limitations. Reject or replan unreachable/colliding goals; do not claim global collision-free guarantees.
- Add bimanual task objectives and configurable relative hand pose; test simultaneous reaches and a simple shared object hold if geometry permits. Maintain feet fixed, posture and CoM priority. Do not add object grasp autonomy unless necessary.
- Add online replanning from estimated current pose/velocity for moving targets, cancellation and failed target tracking; blend boundary states to avoid abrupt commands.

### Acceptance
- Endpoint, derivative continuity, limit checking, reachable/unreachable goal, singularity, collision and interruption tests.
- Demonstrate static target, smooth moving target, two-hand reach and safe rejection of infeasible targets.
- Report Cartesian pose/velocity error, planning time, completion rate, min modeled clearance, foot slip, saturation and falls.

## 8. M11 — Disturbance observer and adaptive control (3–5 days)

- Define nominal plant/model params; introduce seeded payload mass, friction, actuator gain/delay and external torso pushes separately. Establish baseline before adaptation.
- Start with a low-dimensional disturbance observer for CoM acceleration mismatch: augment reduced-order dynamics with bounded slowly varying disturbance d, or use a verified filtered residual observer comparing predicted and measured acceleration. Prefer estimator/model-consistent quantities rather than noisy differentiated position.
- If disturbance is modeled in acceleration, compensate in CoM/task prediction/reference or WBC dynamics. Recompute final constrained solution; never add unchecked residual torque after QP constraints.
- Add optional online recursive least squares for identifiable scalar mass/gain parameter under sufficiently exciting data. Bound parameters; freeze updates during low observability, slip or stale measurements. Do not claim unique separation of friction, payload and external force from the same data without identifiability evidence.
- Compare fixed nominal controller, disturbance observer and optional adaptive model on matched held-out disturbances. Preserve baseline safety behavior.

### Acceptance
- Synthetic disturbance recovery, filtering and saturation tests; zero-disturbance/noise tests; stale/invalid data handling.
- Estimate error where true injected disturbance is known for evaluation.
- Measure tracking RMSE, settling time, recovery rate, actuator effort and any overshoot/instability trade-offs; publish negative results.

## 9. M12 — C++17 / ROS2 real-time-oriented runtime (5–7 days)

- Preserve existing M7 C++ kernels; port tested estimator and MPC/WBC interfaces incrementally with Python/C++ parity tests. Use Eigen, CMake, GTest and compatible solver bindings.
- Keep simulator and ROS2 adapter behind interfaces. Define coherent RobotState, SensorSample, ControllerCommand, ControllerStatus, TrajectoryGoal; include units, frames, sequence and timestamp.
- Proposed simulation scheduling (adjust to model timestep and measured compute): physics 500 Hz; joint control 500 Hz; estimation 200–500 Hz; WBC 100 Hz; MPC 20–50 Hz; planner on demand/5–20 Hz; telemetry 10 Hz. Use integer ratios or deterministic tick accumulator. These are targets, not validated frequencies.
- Deterministic controller loop consumes the latest coherent snapshot; bounded queues for reliable events, latest-value buffer for replaceable state. Specify mutex/condition_variable use, ownership and shutdown; test MPMC only if actual design needs it.
- Separate slow planning, solver workers (if warranted) and telemetry from motor loop. Check age, state version and validity of async results; reject stale commands. Never allow simulated time jumps to corrupt wall-time deadline calculations.
- ROS2 Jazzy on Linux: publish /joint_states, /imu/data, /robot_state_estimate, /controller_status and /diagnostics; optionally use /clock with use_sim_time. Add /execute_reach action with goal validation, progress feedback, cancellation and safe transition. Choose QoS explicitly (sensor best effort where appropriate; reliable commands/events where required).
- Implement watchdog for stale sensors, stale command, nonfinite values, infeasible solves, contact loss and shutdown. Simulation abort/reset is acceptable; do not imply hardware safety certification.
- Add build/test docs, ROS2 launch file, headless demo, C++ profiling and optional rosbag replay.

### Acceptance
- C++ builds, GTest passes, numerical parity against Python fixtures; ROS2 node/action integration tests and cancellation.
- Test bounded queue capacity, concurrent readers/writers, command expiration, shutdown, no deadlock and timeout behavior; sanitizer runs if supported.
- Record p50/p95/p99/max computation and end-to-end latency, deadline misses, throughput and memory where measured. Desktop results are not hard-real-time guarantees.
- If Linux/ROS2 unavailable, deliver tested C++ core and standalone runtime, document integration pending rather than simulate a false ROS2 pass.

## 10. M13 — Optional learning-augmented controller (4–7 days)

Only proceed after M8–M12 are stable. Prefer supervised residual dynamics as a manageable first experiment; residual RL is stretch.

- Generate seeded trajectories with different model parameters, sensor noise and disturbances. Split by episode and parameter distribution to avoid leakage.
- Train a small PyTorch residual model using estimated robot state and nominal command/history; supervision from measured transition residuals or teacher corrections in simulation. Define units and normalization.
- Predict bounded CoM acceleration/model corrections; integrate before final WBC/QP safety constraints. Freeze learning at test time, add out-of-distribution/invalid-output rejection and deterministic fallback.
- Compare nominal MPC/WBC, classical disturbance observer and learned correction on same held-out trials. Report training resources and actual metrics.
- Optional PPO learns bounded residual actions, not raw unconstrained torque; isolate any RL reward tuning from test bank.

Acceptance: reproducible dataset/training, checkpoint with metadata, inference parity, bounds/fallback tests and held-out evaluation. No requirement that learning beats the classical method; report if it does not.

## 11. M14 — Automated validation and portfolio release (3–5 days)

- Build a scenario matrix: nominal stand/reach; multiple target locations; fixed planted-foot push directions/magnitudes; sensor bias/noise/dropout; payload mismatch; solver failure; asynchronous command cancellation.
- Define success/fall/recovery and constraint metrics in config before evaluation. Use >=20 paired trials per scenario when feasible, fixed seeds plus held-out seeds, and report denominator, uncertainty and failures.
- Ablations: truth vs IMU-only vs EKF; LQR vs MPC; nominal vs observer; Python vs C++ latency; optional learned residual. Control all other dimensions per comparison.
- Benchmark scripts should output machine-readable results, aggregate plots, config hashes, versions, machine specs and exact reproduction commands.
- Add automated unit/integration/CI tests using CPU headless mode; regression tolerances based on real baseline data. Avoid nondeterministic tests or instant-faked pass checks.
- Create a replay/dashboard with target/actual hand pose, base estimate/truth, uncertainty, CoM/support polygon and torque/solver timeline; disclose estimator truth only as evaluation.
- Record a concise demo: introduce problem; show reaching; apply disturbance; show recovery/abort and real plots. Include limitations, scope and source attribution.

Acceptance: reproducible clean build, actual test output, benchmark artifact, README architecture/equations, demo, and failure cases. Do not publish proprietary Nimble material.

## 12. Proposed code organization and commands

Adapt these locations to the existing repository, do not duplicate modules:

    src/humanoid_wbc/estimation/{sensors.py,eskf.py,contact.py}
    src/humanoid_wbc/control/{mpc.py,disturbance_observer.py}
    src/humanoid_wbc/planning/{trajectory.py,collision.py,task_planner.py}
    cpp/{estimation,control,runtime,tests}/
    ros2_ws/src/{robot_interfaces,humanoid_control,humanoid_bringup}/
    configs/{estimator,mpc,planner,disturbances,benchmarks}/
    benchmarks/{scenarios.py,evaluate.py,report.py}
    docs/math/{eskf.md,mpc.md,observer.md}
    docs/PROGRESS.md

Proposed CLI (implement and document, do not assume exists):
    uv run pytest -q
    uv run humanoid-wbc demo --task reach --estimator eskf --balance mpc
    uv run humanoid-wbc benchmark --scenario sensor-dropout --seeds 20
    uv run humanoid-wbc benchmark --scenario push-recovery --compare lqr,mpc
    uv run humanoid-wbc benchmark --scenario payload --compare nominal,observer
    cmake -S . -B build && cmake --build build
    ctest --test-dir build --output-on-failure
    colcon build
    colcon test

## 13. Resume-aligned evidence

Draft bullets to earn through implementation. Do not use until validated. Replace brackets with measured values; omit unsupported claims.

1. Developed a 29-DOF humanoid whole-body controller using inverse dynamics, Jacobian-based motion tracking and constrained QP contact optimization, achieving [measured tracking RMSE / task success].
2. Implemented a contact-aided error-state EKF in C++17 fusing IMU, encoders and foot-contact measurements, reducing [measured relative-state error] versus IMU-only integration.
3. Designed constrained receding-horizon MPC for center-of-mass balance, improving [measured recovery time or fall rate] under matched disturbances versus LQR.
4. Architected a multithreaded C++17/ROS2 motion-control runtime with timestamped sensor fusion, asynchronous planning, command watchdogs and [measured latency / test count].
5. Optional: Implemented bounded learning-based residual compensation for dynamics mismatch, achieving [measured result] on unseen payloads/disturbances.

Core final deliverable should emphasize bullets 1–4. Metrics should be real, explicitly scoped to simulation, and backed by tests/logs.

## 14. Codex start prompt

Read the original Humanoid_WBC_Codex_Implementation_Plan.md and this continuation in full, as well as AGENTS.md, docs/PROGRESS.md and the current repository. Inspect and verify M0–M7 rather than assuming completion. Implement M8 only: build the timestamped simulated sensor interface, contact-aided error-state EKF from first principles, validate quaternion/covariance math, integrate estimated-state feedback, add C++ parity tests where practical, and benchmark against oracle and IMU-only baselines. Preserve existing controllers, do not leak MuJoCo truth into the normal estimation/control path, run tests and update docs/PROGRESS.md. Stop for review before M9.

After review: "Read both plans and docs/PROGRESS.md. Execute the next incomplete advanced milestone only. Explain math and design, implement and test, run a reproducible demo, record actual results and limitations, and stop for review."

## 15. Assumptions and research references

- Original plan M0–M7 remains the prerequisite. This continuation replaces only its optional M8 direction.
- The estimated advanced schedule is roughly 4–6 additional weeks, dependent on existing controller stability, Linux access and integration complexity. M13 can be skipped.
- CPU Mac first; Linux required for the proposed ROS2 environment. No dependency installation or algorithms have been executed by this document.
- Hartley et al., contact-aided InEKF: https://arxiv.org/abs/1904.09251
- MuJoCo: https://github.com/google-deepmind/mujoco
- OSQP: https://osqp.org/
- Eigen: https://eigen.tuxfamily.org/
- ROS2 Jazzy: https://docs.ros.org/en/jazzy/
