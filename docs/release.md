# M14 simulation validation

Historical release at `85a746c`. For the subsequent paired rerun and
controller corrections, see [M14 revalidation](BENCHMARKS.md).

[Video](experiments/m14/reach.mp4) · [Summary and environment](experiments/m14/summary.json)
· [All trials](experiments/m14/trials.json) · [Python output](experiments/m14/pytest.txt)
· [CTest output](experiments/m14/ctest.txt)

## Results

The [predefined configuration](../configs/release.json) pairs seeds 42–46
and held-out 500–514 in each group. Of 440 trials, **346 ran to completion,
40 stopped as required, and 54 stopped unexpectedly**. No fall threshold
was crossed before a stop. A guarded stop is not evidence the robot would
have stayed upright. There were no measured torque-limit violations.

| Comparison | Result |
|---|---|
| Standing, 3 s | Oracle 20/20, IMU only 6/20, Python ESKF 20/20, C++ ESKF 20/20 |
| Three left-hand targets, 5 s | 19/20 each; seed 503 reached the WBC iteration limit on all three |
| 5 N, each of ±X and ±Y | 20/20 per direction for both bounded LQR and MPC |
| 15 N, +X | LQR 0/20, MPC 9/20; all failures were WBC iteration stops |
| Doubled IMU noise and initial bias spread | 18/20; two WBC iteration stops |
| Torso payload mismatch | 20/20 |
| IMU outage / one-iteration WBC | 20/20 expected zero-command aborts each |
| Asynchronous cancellation | 16/20; four command expirations, not successful holds |

![Pass fractions and Wilson intervals](experiments/m14/matrix.png)

Points are fractions of all attempts. Intervals are marginal 95% Wilson
intervals (20/20 still has a lower bound near 84%); they are not paired
significance tests. Seeds repeat between groups, not 440 independent robots.
`eskf` in push rows denotes MPC with the same Python estimator as `lqr`.
The `cpp` standing comparison changes only the ESKF kernels. Mean per-run
95th-percentile sensor processing was 273 µs Python vs 149 µs native via
ctypes. These measurements include shared fusion overhead under parallel
CPU load, not full-loop latency. The oracle's diagnostic estimator is not
used for feedback. Oracle control can start before sensor initialization.

The [M13 ablation](math/M13.md) adds 120 separate matched push/payload runs
(seeds 300–319). Fixed, classical and learned modes recovered 20/20 per
regime. The observer had the lowest mean CoM error. The [M11 stress
study](math/M11.md) uses different headings and durations; do not pool it
with this release matrix.

## Scoring and failure interpretation

Each ordinary pass requires the entire duration, under 20 mm horizontal
foot-site slip, torque violation at most 1e-6 Nm and accepted WBC residual at
most 0.005. Reaches additionally require under 10 mm final position error.
Standing completion is not an estimator accuracy test. Pushes run from
1.0 to 1.1 s and require the final 0.5 s continuously within 5 mm horizontal
CoM error and 10 mm/s speed. A pelvis below 0.55 m or tilt above 0.5 rad
counts as an observed fall. Outage and solver tests require the specific
fault and zero controls. Cancellation requires a completed five-second
runtime, cancelled status and no outstanding plan. Statistics on completed
runs exclude truncated trajectories; raw records retain abort times.

The replay uses M10 seed 42, a 25 mm forward / 12 mm upward reach, and a
5 N +X push at 1.5–1.6 s. The hand finished 0.874 mm from the goal; peak
horizontal foot slip was 0.527 mm. This demonstrates task continuation, not
the separate standing recovery criterion. The cursor follows a recorded
trace. Shading shows the push and marginal ±3σ base estimate. The rectangle
is the nominal inner support box; CoP is **commanded**, not measured.
Telemetry records full world hand positions and wxyz orientations, while
the display selects X and angular error. Estimator truth is evaluation only.
The plant rendering and hand samples follow the command by one 2 ms step.

## Reproduction

Use [the M12 prerequisites](runtime.md). From a clean checkout:

```sh
uv sync --frozen
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
ctest --test-dir build --output-on-failure
uv run --frozen pytest -q
uv run python benchmarks/learning.py
uv run python benchmarks/release.py
uv run python benchmarks/replay.py
```

The last command requires offscreen MuJoCo rendering and FFmpeg with libx264
(`brew install ffmpeg` on macOS). It writes `artifacts/m14/replay.json`,
`dashboard.png` and `reach.mp4`. Release evaluation writes `summary.json`,
`trials.json` and `matrix.png` there. The summary includes config and lock
digests, versions, platform and logical CPU count. Four workers run the
matrix; cancellation runs separately after worker shutdown. Scheduling,
solver timing, and asynchronous watchdog outcomes vary with machine load.
The checked-in results are one run, not a best-of selection.

The [CPU workflow](../.github/workflows/validation.yml) builds on Ubuntu,
runs both suites and checks deterministic seed-42 scenarios with `--smoke`.
It uploads the smoke report separately. Wall-time stress and deliberately
weak baselines are recorded rather than asserted as universal passes.
The full matrix is for release evaluation, not a CI timing gate.
Source and license: [pinned Unitree G1 via MuJoCo Menagerie](../assets/provenance.md).
