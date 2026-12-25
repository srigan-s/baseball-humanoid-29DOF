import pytest

from humanoid_wbc.tasks.coach import compare, select


def test_failed_stage_proposes_prior_checkpoint_on_paired_scenarios_only():
    rows = [dict(seed=12, passed=False, failure='No swing')]
    metrics = dict(stages=[dict(level=3, promoted=False, trials=rows)])
    assert select(metrics)['candidate'] == 2
    assert select(metrics, 'fixed')['candidate'] == 3
    assert not compare(rows, rows)['improved']
    assert compare(rows, [dict(seed=12, passed=True)])['improved']
    with pytest.raises(ValueError):
        compare(rows, [dict(seed=13, passed=True)])
