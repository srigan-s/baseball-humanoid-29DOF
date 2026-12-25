"""M15 pivot impact refinement study; coarse cases are diagnostics, not defaults."""
from dataclasses import replace
from pathlib import Path

from humanoid_wbc.simulation.baseball import BaseballScene, Physics
from humanoid_wbc.tasks.baseball import impact_metrics
from humanoid_wbc.telemetry.files import write_json


def sweep():
    cfg = Physics.load()
    rows = []
    for rate in (8., 16., 24.):
        group = []
        for divisor in (4, 2, 1, .5):
            for iterations in (10, 50):
                c = replace(cfg, timestep_s=cfg.timestep_s/divisor, solver_iterations=iterations,
                            bat_rate_rad_s=rate)
                e = BaseballScene(c)
                e.reset('impact')
                try:
                    for _ in range(50*e.log_stride):
                        e.step()
                    result = impact_metrics(e)
                except RuntimeError as exc:
                    result = dict(passed=False, failure=str(exc))
                group.append(dict(rate_rad_s=rate, timestep_s=c.timestep_s, iterations=iterations,
                                  events=e.events, **result))
        reference = group[1].get('exit_speed_m_s')
        for row in group:
            speed = row.get('exit_speed_m_s')
            row['relative_speed_error'] = abs(speed/reference-1) if reference and speed else None
        rows.extend(group)
    passed = all(r['passed'] and r['relative_speed_error'] is not None
                 and (r['timestep_s'] > cfg.timestep_s or r['relative_speed_error'] < .05)
                 for r in rows)
    return dict(passed=passed, trials=rows)


if __name__ == '__main__':
    report = sweep()
    write_json(Path('artifacts/m15/sweep.json'), report)
    for row in report['trials']:
        print(row['rate_rad_s'], row['timestep_s'], row['iterations'],
              row.get('exit_speed_m_s'), row['relative_speed_error'], row.get('failure'))
    if not report['passed']:
        raise SystemExit('Impact or refinement check failed')
