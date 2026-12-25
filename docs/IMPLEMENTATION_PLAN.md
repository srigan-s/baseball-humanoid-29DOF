# Humanoid-WBC — Codex implementation plan
## A practical extension of Srigan Siva's Nimble Controls Challenge

### 1. Objective and scope

Build a simulation-first whole-body motion controller for a Unitree G1 humanoid that stands with both feet planted, reaches Cartesian hand targets, regulates its center of mass (CoM), rejects moderate external disturbances and respects modeled actuator and contact constraints.

The project combines the three Nimble take-home concepts into one coherent system:
- Part 1 — FK, Jacobians and joint torque mapping: humanoid hand/foot kinematics and wrench mapping.
- Part 2 — cart-pole state feedback and pole placement: simplified inverted-pendulum balance model and LQR.
- Part 3 — constrained thrust allocation: quadratic optimization of ground reaction forces and eventually joint torques.

MVP: double-support standing, one-hand reaching, push recovery, measured comparisons. Stretch: two-hand reaching, model mismatch, residual learning, MPC, ROS2. No walking, baseball, LLM agent, large RL training, or physical robot deployment needed for v1. No proprietary challenge material should be copied into a public repository without permission; implement the concepts afresh and cite public sources.

### 2. Instructions for Codex

1. Inspect existing AGENTS.md, repository, platform, installed software, Git status and any authorized local files before editing.
2. Work on one milestone at a time. Start at M0. Preserve existing source code and user edits.
3. For each milestone, first explain the mathematics, inputs/outputs and coordinate-frame conventions; implement the smallest working version; write and run tests; produce a reproducible demo; document real results and stop for review.
4. Maintain docs/PROGRESS.md with milestone status, decisions, commands, test output, limitations and next action.
5. Do not mark unrun tests as passed, invent benchmark results or hard-code success. If dependencies are unavailable, explain the blocker; do not install unrelated software or start paid compute.
6. Use explicit units, named joint/contact IDs, clean interfaces, deterministic simulation time and reproducible seeds. Prefer readable code over unnecessarily complex frameworks.
7. Keep baseline controllers alongside improvements. Cite sources and distinguish existing libraries/assets from original contributions.
8. If a milestone fails, diagnose it before moving on. A verified fixed-base or simple standing controller is preferable to an unverified floating-base demo.

### 3. Technology decisions

| Layer | Platform |
|---|---|
| Robot | Unitree G1 model from MuJoCo Menagerie (pin upstream revision and preserve license) |
| Simulation | MuJoCo Python API, MJCF, CPU |
| Local development | Apple Silicon macOS; uv, Python 3.11 or compatible, Git |
| Initial numerical controller | NumPy, SciPy, OSQP (sparse convex QP) |
| C++ core | C++17, Eigen, CMake, GTest, pybind11 adapter if useful |
| Plotting and evaluation | CSV/JSONL logs, Matplotlib, pytest |
| Optional | PyTorch for residual dynamics; ROS2 Jazzy on Linux after core works |

Use Python for quick simulation/control prototypes, then port verified numerical kernels to C++17. Retain a Python reference implementation for parity testing. No GPU or ROS2 required for MVP. Verify dependencies and their versions on the actual system; do not assume all packages or model variants are installed.

### 4. Architecture

    Cartesian hand target + posture target
                 |
        trajectory generator / IK
                 |                       CoM reference
                 |                             |
                 |                      balance controller (LQR)
                 |                             |
                 +------ task acceleration references ------+
                                                             |
                    state feedback -> whole-body QP + guards
                                             |
                                    joint torque commands
                                             |
                                MuJoCo floating-base G1
                                             |
                           q, v, base pose, foot contacts

Start with fixed-base kinematics and position targets; switch to floating-base torque control only when the model and actuator semantics are validated. Do not send torque values into position actuators. Use a separately named simulation variant with explicit torque motors or correctly mapped actuator forces; document gear ratios, ranges, damping and limits. Keep the upstream asset unchanged.

### 5. Repository layout

    humanoid-wbc/
      README.md
      AGENTS.md
      pyproject.toml
      uv.lock
      CMakeLists.txt                 # when C++ stage begins
      assets/
        provenance.md
        scenes/                    # local scene variants
      configs/
        standing.yaml
        reaching.yaml
        disturbances.yaml
      src/humanoid_wbc/
        simulation/
          model.py
          robot_interface.py
          viewer.py
        kinematics/
          fk.py
          jacobian.py
          ik.py
        control/
          trajectory.py
          joint_pd.py
          lipm.py
          lqr.py
          force_allocator.py
          whole_body_qp.py
          supervisor.py
        tasks/
          stand.py
          reach.py
          push_recovery.py
        telemetry/
        cli.py
      cpp/                         # verified algorithms ported here
      tests/unit/
      tests/integration/
      benchmarks/
      docs/
        PROGRESS.md
        ARCHITECTURE.md
        math/
        experiments/
      artifacts/                   # large results ignored by Git

### 6. Milestones

#### M0 — Install and simulate (day 1)

- Inspect system and initialize this repo if empty. On macOS, install uv only if needed (e.g. brew install uv).
- In the new project: uv init --package --python 3.11; uv add mujoco numpy scipy osqp matplotlib pyyaml; uv add --dev pytest. Use compatible versions and commit uv.lock.
- Obtain MuJoCo Menagerie G1 assets from the public repository, pin commit, document license and exact model variant. Do not copy private Nimble source.
- Compile model; inspect nq/nv/nu, joint names, limits, body IDs, actuator types and gear, floating-base quaternion, contact geometry, parked reference pose.
- Implement simulation adapter, headless smoke test and optional passive viewer. On macOS use mjpython for passive viewer if required by installed MuJoCo.
- Proposed simulation rates: physics timestep initially 0.002 s (500 Hz), controller 0.005–0.01 s if integral multiple of physics timestep; choose compatible settings and log actual frequencies. For example 0.002 s physics with 0.01 s control = five steps per command. Do not claim real-time guarantees.
- Acceptance: isolated model compiles, headless simulation runs 1,000 steps with finite state, state/actuator metadata printed. A robot falling without a controller is expected; model load is not standing validation.

#### M1 — Robot kinematics (days 2–3) — Nimble Part 1

- Define world, pelvis, hand and foot frames; define pose representation and quaternion convention.
- Create RobotState(q, v, timestamp), named frame/actuator map, state and pose readers.
- Implement FK for a small serial-chain reference using transforms, then integrate MuJoCo sites for humanoid hand/foot pose. Compare against the engine at multiple configurations.
- Compute spatial/site Jacobians, validate using finite differences in tangent space (nq and nv differ for floating base; use quaternion-aware integration). Check twist ordering and world/body frame consistency.
- Implement wrench-to-generalized-force mapping: tau_generalized = J^T F; document that floating-base generalized forces are not actuated joint commands and must be projected through the actuation map.
- Implement damped least-squares IK: dq = J^T (J J^T + lambda² I)^(-1) e. Solve linear systems rather than explicitly inverting. Add step limits, joint-limit handling and singularity tests.
- Use a fixed-pelvis variant and upper-body joint position commands to reach static targets. Keep base and legs fixed.
- Acceptance: FK/finite difference checks pass within justified tolerances; IK converges on reachable targets, gracefully rejects unreachable targets. Save hand trajectory and error plots.

#### M2 — Joint control and simplified balance (days 4–6) — Nimble Part 2

- Implement joint PD: tau = Kp(q_ref-q) + Kd(v_ref-v), with documented signs, units and saturation. Start on one joint or fixed-base arm; compare tracking with and without gravity compensation where appropriate.
- Create an isolated 1D linear inverted pendulum (LIPM) with constant CoM height h, x_ddot = (g/h)(x-p), p = center of pressure (CoP). State [x, x_dot]. A=[[0,1],[g/h,0]], B=[[0],[-g/h]]. Derive both x and y cases.
- Implement continuous LQR using CARE or discretize with ZOH and solve DARE. Use the matching feedback and cost assumptions. Compare poles and closed-loop response to uncontrolled model.
- Set desired CoM reference, compute CoP command, saturate within modeled support polygon. Explain that saturation can invalidate linear closed-loop stability assumptions.
- Simulate nominal initial offsets and impulses in simple LIPM. Add step response plots, eigenvalues, gain matrices and recovery times.
- Acceptance: analytical model signs verified; feasible initial disturbances recover in LIPM tests; out-of-support requests are clipped or declared infeasible. Clearly label LIPM as a simplified model, not full humanoid validation.

#### M3 — Ground force allocation (days 7–8) — Nimble Part 3

- Begin with a static two-foot load-sharing problem. Optimize individual contact forces f_i, not arbitrary unconstrained thrust.
- Minimize weighted wrench tracking error and force regularization, subject to linear friction pyramids and unilateral normal forces. For each contact: f_z >= 0, |f_x| <= mu f_z, |f_y| <= mu f_z using a documented conservative pyramid/inner approximation if desired.
- Use contact points r_i relative to CoM: total force = sum f_i, total moment = sum r_i cross f_i. Gravity requires sum f_z = mg at static equilibrium. Dynamic desired net contact force is m(a_com - g_vector).
- For foot patches, model multiple corner contact points or an equivalent wrench with explicit CoP bounds; do not claim that a single point provides arbitrary ankle moment. Use modeled active contacts and frame conventions.
- Implement OSQP solver wrapper with status handling, infeasibility reporting and no unbounded/fabricated torque fallback. Preserve warm-start and setup/reuse decisions in docs.
- Acceptance: symmetric equal-height stance distributes static load near evenly; shifted CoM produces feasible redistribution; friction/negative-force violations rejected; deliberately infeasible target handled. Compare force balance residuals with numerical tolerance.

#### M4 — Floating-base standing and whole-body QP (days 9–12)

- Validate true actuator force/torque interface with small individual actuator tests. Load a full floating-base model and foot-contact geometry. Stabilize one known stance first; use a documented nominal posture and temporary supports only for debugging, never in final standing benchmark.
- Begin with gravity-compensated posture tracking where feasible; demonstrate that unsupported floating-base gravity compensation alone is not a balance guarantee.
- Whole-body dynamics:
  M(q) qdd + h(q,v) = S^T tau + Jc^T f
  with S mapping actuated torques into generalized coordinates; h includes gravity and velocity bias under chosen sign convention.
- Decision variables: generalized acceleration qdd, actuator torques tau, active contact forces f. Enforce rigid-body dynamics and stationary feet acceleration Jc qdd + Jc_dot v = 0 for modeled sticking contacts.
- Costs: CoM acceleration tracking from balance loop, posture acceleration tracking, hand task (enable later), torque/force regularization. Task accelerations use J qdd + Jdot v. Derive and verify Jdot v (e.g. finite difference in tangent space). Use hard constraints for torque limits, contact/friction and dynamics; optional task slacks only with explicit penalties and reporting.
- Include joint position/velocity bounds via one-step predictions if implemented accurately, and limit commands; do not claim guaranteed collision avoidance. Respect solver status and monitor physics-contact consistency. The optimized contact force is a prediction, not a direct simulator command.
- Integrate actual robot torque actuation and step physics. Do not inject optimized contact forces into the robot as external forces.
- Measure pelvis orientation/height, foot slip, CoM projection, contact loading, solver residuals, saturation, and actual simulation stability. If full WBC infeasible, debug static stance and simplify tasks.
- Acceptance: unassisted double-support stance over a configurable 10 s baseline; falls and feasibility explicitly reported. Test different initial small offsets. No walking or single-support requirement.

#### M5 — Coordinated reaching (days 13–14)

- Add a Cartesian hand reference trajectory with velocity/acceleration-limited waypoints, leaving feet planted.
- Use hand task J_hand qdd + Jdot_hand v ≈ a_des, keeping CoM/stance higher priority via documented weighting or hierarchy.
- Compare fixed-base upper-body IK, nominal standing with arm tracking, and integrated whole-body QP only under comparable conditions. Evaluate easy static targets before moving targets; add one-arm then optional dual-arm.
- Monitor hand RMSE, task completion, foot slip, CoM shift, torso tilt, torque constraints and QP feasibility. Refuse/replan infeasible targets.
- Acceptance: reach several preselected feasible targets without a fall; report any missed targets. Save a reproducible simulation replay with target vs actual hand position and CoM.

#### M6 — Disturbance rejection and validation (days 15–17)

- Apply reproducible moderate pushes in simulation at torso (document direction, magnitude, duration, impulse); start small and increase until failure. Include payload/model mass mismatch and measurement noise as separate tests.
- Standardize initial pose, random seeds, disturbance conditions and observation availability. Compare baseline posture controller against LQR/QP controller on same conditions.
- Define "fall" before benchmarking (e.g. pelvis height or torso angle threshold plus termination); define recovery as state inside selected tolerance for a continuous interval. Log ground truth separately from measurements.
- Compute hand tracking RMSE, CoM error, time to recover, max torso tilt, fall rate, constraint violations and p50/p95/p99 solver compute time. Distinguish compute timing from simulated time and desktop scheduling.
- Gate: publish actual measured results for at least 20 paired trials per disturbance regime when feasible; report seed count, failures, tradeoffs and limitations. No fabricated percentage improvement.

#### M7 — C++ Robotics SWE extension (days 18–21)

- Port proven FK/Jacobian (if standalone), LQR feedback and/or contact allocation kernel to C++17 using Eigen and suitable OSQP bindings, after checking package compatibility. Keep Python MuJoCo adapter; pybind11 or an executable interface can bridge the core.
- CMake and GTest; compare fixed fixtures across Python and C++ and benchmark compute latency.
- Implement a bounded command buffer with mutex/condition_variable, command expiration, safe shutdown and concurrency tests if it serves runtime; don't introduce threads solely for appearance.
- Gate: C++ builds, GTest passes, parity verified within documented tolerance; demo can select Python/reference or C++ backend. Document actual runtime environment; no hard-real-time claim.

#### M8 — Optional research extension (after MVP)

Choose exactly one:
- Learn a bounded residual acceleration/torque correction for payload/friction mismatch using PyTorch and simulated rollouts. Use validation/test split, baseline parity and safety checks; avoid privileged truth at inference.
- Replace LIPM LQR with constrained receding-horizon MPC, optimizing predicted states and CoP bounds, then applying only the first input.
- ROS2 Jazzy adapter on compatible Ubuntu: sensor/state topics, hand target actions, diagnostics, cancellation and watchdog.
Only attempt after the core reaches and balances reliably. No GPU training necessary unless a later experiment genuinely requires it.

### 7. Test and evaluation principles

Use pytest for unit tests and headless integration tests. Add C++ parity/GTest later. Evaluate controller under:
- FK/Jacobian finite difference, singularity and frame conversion.
- LIPM open vs closed-loop stability, support bounds and unreachable cases.
- Force allocation equilibrium, symmetry, friction and infeasibility.
- WBC dynamics residual, joint/torque limit violations, active foot contacts, task tracking, fallback handling.
- Multiple random seeds, push directions, and disturbance magnitudes. Separate nominal vs perturbed scenarios.

Target acceptance numbers are design goals, not reported achievements. Record exact thresholds in configuration before experiments. Keep simulation logs and both failure and success videos. Publish only validated results.

### 8. Proposed developer CLI

Build incrementally; these commands are intended deliverables, not existing commands:

    uv run pytest -q
    uv run humanoid-wbc inspect
    uv run humanoid-wbc demo --task fixed-base-reach
    uv run humanoid-wbc demo --task lipm
    uv run humanoid-wbc demo --task stand
    uv run humanoid-wbc demo --task reach
    uv run humanoid-wbc benchmark --scenario push-recovery --seed 42
    cmake -S . -B build
    cmake --build build
    ctest --test-dir build --output-on-failure

Document actual CLI after implementation. Default to headless CPU for tests; viewer optional.

### 9. Final demo and deliverables

1. Standing humanoid with planted feet.
2. Hand reaches target while center of mass remains controlled.
3. Apply a simulated push and show recovery or transparent failure.
4. Plot target/actual hand position, CoM, support polygon/CoP, joint torques, solver timing.
5. Produce baseline comparison with quantitative metrics and a short demo clip.
6. README with setup, architecture, equations, reproduction instructions, upstream attribution, tradeoffs and known limitations.

### 10. Codex start prompt

Read this implementation plan and existing repository instructions. Execute M0 only. Inspect my machine and repository before changing anything. Set up the minimal project, obtain and attribute the G1 model if available, implement a headless simulation smoke test and optional viewer, run the tests, record exact commands/results in docs/PROGRESS.md and explain the system from first principles. Stop for review. Do not begin M1 or install GPU tools. If the environment lacks access, explain the blocker and preserve whatever verified smoke tests can run.

Recurring prompt: Read this plan and docs/PROGRESS.md. Execute the next incomplete milestone only. Explain equations and design choices, implement readable tested code, run the relevant tests and demo, record actual results and stop for review.

### 11. References

- MuJoCo: https://github.com/google-deepmind/mujoco
- Unitree G1 model: https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1
- OSQP: https://osqp.org/
- Eigen: https://eigen.tuxfamily.org/
- MuJoCo MPC (optional future reference): https://github.com/google-deepmind/mujoco_mpc

Planning assumptions: simulation first, no physical hardware, CPU on Mac, time estimates approximately three weeks after successful dependency installation. This is a plan, not an implemented or validated controller; full floating-base WBC is the highest-risk milestone and may require additional iterations.
