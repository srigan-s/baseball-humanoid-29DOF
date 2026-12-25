"""Evaluate the frozen model on disjoint plant regimes and episode seeds."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from humanoid_wbc.control.learned import CHECKPOINT
from humanoid_wbc.tasks.disturbance import trial
from humanoid_wbc.telemetry.files import write_json


def evaluate(job):
    case,seed,mode = job
    return trial(case,seed,mode=='observer',learned=mode=='learned')


def main():
    modes = ('fixed','observer','learned')
    cases = ('push','payload')
    jobs = [(case,seed,mode) for case in cases for seed in range(300,320) for mode in modes]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate,jobs))
    summary = []
    for case in cases:
        for mode in modes:
            group = [r for r in rows if r['case']==case and r['mode']==mode]
            completed = [r for r in group if r['completed']]
            item = dict(case=case,mode=mode,trials=len(group),completed=len(completed),
                        recovered=sum(r['recovered'] for r in group),
                        fallback_ticks=sum(r.get('fallbacks',0) for r in group),
                        failures=[(r['seed'],r['failure']) for r in group if r['failure']])
            for key in ('com_rmse_m','torque_rms_nm','peak_error_m','settled_s','push_rmse_m_s2'):
                values = [r[key] for r in completed if r[key] is not None]
                item[key] = float(np.mean(values)) if values else None
            summary.append(item)
            print(item)
    output = Path('artifacts/m13')
    write_json(output/'trials.json',dict(trials=rows))
    write_json(output/'summary.json',dict(checkpoint_sha256=sha256(CHECKPOINT.read_bytes()).hexdigest(),
                                         seeds=[300,319],summary=summary))


if __name__ == '__main__':
    main()
