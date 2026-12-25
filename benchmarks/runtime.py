"""Capture an unpaced closed-loop trial, then profile native command replay."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from humanoid_wbc.simulation.model import ROOT
from humanoid_wbc.simulation.runtime import RuntimeExperiment
from humanoid_wbc.telemetry.files import write_json


def profile(samples, budget):
    values = np.asarray(samples)
    return dict(count=len(values), deadline_misses=int(np.sum(values >= budget)),
                us_p50_p95_p99_max=np.percentile(values*1e6,[50,95,99,100]).tolist())


def run(output, scenario):
    e = RuntimeExperiment(scenario)
    times = []
    start = perf_counter()
    try:
        for _ in range(2500):
            before = perf_counter()
            e.step()
            times.append(perf_counter()-before)
        elapsed = perf_counter()-start
    finally:
        e.close()
    expected = {'stand':'idle','cancel':'cancelled'}.get(scenario,'succeeded')
    if e.pending is not None or e.planner.status.value != expected:
        raise RuntimeError(f'Incomplete {scenario}: {e.planner.status.value} {e.planner.reason}')
    output.mkdir(parents=True,exist_ok=True)
    trace = output/'commands.txt'
    with trace.open('w') as stream:
        print(len(e.frames),file=stream)
        for row in (*e.bounds,*e.frames):
            print(*row,file=stream)
    replay = subprocess.run([ROOT/'build/wbc_runtime',trace],text=True,
                            capture_output=True,timeout=15)
    if replay.returncode:
        raise RuntimeError(replay.stderr)
    report = dict(scenario=scenario,simulated_s=float(e.data.time),status=e.planner.status.value,
                  ticks_per_s=len(times)/elapsed,physics_cycle=profile(times,.002),
                  tick_to_dispatch=profile(e.dispatch_times,.002),
                  control=profile(e.solver_timings[1:],.01),
                  planning_ms=e.planning_ms,replay=json.loads(replay.stdout))
    write_json(output/'summary.json',report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',choices=['stand','static','both','moving','cancel'],default='both')
    parser.add_argument('--output',type=Path,default=Path('artifacts/m12'))
    args = parser.parse_args()
    run(args.output,args.scenario)
