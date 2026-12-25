# M12 standalone simulation runtime

The standalone path exercises MuJoCo with the M8 C++ ESKF, M9 MPC, M10
two-hand planning and inverse dynamics. It has **no hardware output**.
The native executable replays the motor boundary; it is not a second physics
engine or a native implementation of the full controller.

## Build and run

On macOS use `brew install cmake eigen googletest uv`. On Ubuntu 24.04 use
`sudo apt install build-essential cmake libeigen3-dev libgtest-dev` and
install uv separately. From the repository root:

```sh
uv sync --frozen
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
ctest --test-dir build --output-on-failure
uv run pytest -q
uv run python benchmarks/runtime.py
uv run python benchmarks/runtime.py --scenario cancel --output artifacts/m12/cancel
./build/wbc_runtime artifacts/m12/commands.txt
```

The benchmark also accepts `stand`, `static`, `moving` and `both` (default).
Use a separate output directory per run. A watchdog stop exits with an error;
do not treat a previous summary left in the directory as a new measurement.

## Ownership and timing

The simulation thread owns the plant, sensor fusion, solver and native gate.
It samples at 500 Hz and issues the first WBC command at tick 5 after sensor
initialization. Every fifth tick solves inverse dynamics; every fourth WBC
tick replans CoP. The native XY task maps bounded CoP, estimated position,
Jacobian bias and optional disturbance to desired acceleration. Python still
assembles and solves both OSQP problems. C++ does not optimize torques here.

The motor gate checks all 29 torque limits, finite values, solver status,
double support, consecutive 2 ms simulation ticks and source epoch, sequence
and time. The oldest sensor must be at most 20 ms old. A command expires
after five ticks or 10 ms of steady time from the source computation, even
if simulated time stalls between calls. This is checked at dispatch, not by
an independent timer. Faults latch zero output until reset; exceptions close
the adapter. Stopping a simulation is **not** a physical safe-stop strategy.

The single planning worker receives a copy of the last estimated configuration
and velocity and private MuJoCo scratch data. One request can be outstanding;
a second request is rejected. The simulation thread consumes finished paths
only at WBC boundaries and checks the reset generation, originating planner,
path identity, 50-tick age and independent 50 ms wall limit. These are
simulation budgets, not proven worst cases. Cancellation submits a braking
hold. Shutdown clears controls before waiting for the worker. Python scheduling
and the GIL can still delay dispatch.

`cpp/include/wbc_runtime.h` defines the native timestamped contracts.
`Latest<T>` copies a coherent value under one mutex. `Events<T,N>` rejects
overflow, waits with a predicate and steady deadline, wakes on close and
drains queued items before returning empty. Native replay publishes status
each tick and queues a telemetry sample every 50 ticks (10 simulated Hz);
the consumer runs separately and joins on shutdown. No lock-free claim.

Replay reads a count (1–100,000), then 29 lower and 29 upper torque bounds.
Each frame contains epoch, sequence, simulation ns, oldest sensor ns, contact
and fresh-command flags. Fresh rows append source epoch, sequence, ns,
solver-success flag and 29 torques in Nm. Replay assigns fresh local wall
timestamps; it cannot reproduce historical scheduling stalls. Bad input,
overflow or a rejected command exits nonzero.

## Measurement

One unpaced macOS two-hand run (seed 42), in microseconds:

| Boundary | p50 | p95 | p99 | Max | Budget misses |
|---|---:|---:|---:|---:|---:|
| Full physics cycle | 168 | 1,352 | 1,475 | 7,067 | 4/2,500 at 2 ms |
| Start of tick to gated output | 128 | 1,311 | 1,435 | 6,989 | 4/2,495 at 2 ms |
| Controller computation | 1,032 | 1,272 | 1,348 | 1,919 | 0/499 at 10 ms |
| Native replay gate through status dispatch | 0.083 | 0.125 | 1.750 | 10.625 | 0/2,495 at 2 ms |

Throughput was 2,474 physics ticks/s. Planning took 11.3 ms off-thread.
Dispatch latency starts at sensor processing, not physical acquisition;
controller timing excludes the first initialization tick. Replay excludes
file parsing, physics and solving. Sub-microsecond values are limited by
timer resolution. A development trial during concurrent compilation stopped
on wall expiration at tick 382. Neither averages nor the isolated run
establish hard real-time operation. Memory was not profiled.
[Machine-readable results](experiments/m12_runtime.json).

For sanitizer builds configure separate Debug trees with
`-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"`
or `-DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer"`, then
build and run CTest. For the thread build select `-R 'Events|Latest|MotorGate'`.

## Pending Linux integration

ROS 2 Jazzy was unavailable on the development Mac. No node, launch file or
action is shipped as validated. On Ubuntu 24.04 the remaining scope is a
ROS adapter with best-effort `/joint_states` and `/imu/data`, coherent
`/robot_state_estimate`, reliable `/controller_status` and `/diagnostics`,
and a reliable `/execute_reach` action with validation, feedback, cancellation
and hold. Verify launch, time discontinuities, cancellation and shutdown on
Linux separately. The standalone cancellation demo is not a ROS action test.
