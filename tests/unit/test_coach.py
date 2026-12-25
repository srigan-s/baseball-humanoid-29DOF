import pytest

from humanoid_wbc.tasks.coach import agent_plan, compare, select


def test_failed_stage_proposes_prior_checkpoint_on_paired_scenarios_only():
    rows = [dict(seed=12, passed=False, failure='No swing')]
    metrics = dict(stages=[dict(level=3, promoted=False, trials=rows)])
    assert select(metrics)['candidate'] == 2
    assert select(metrics, 'fixed')['candidate'] == 3
    assert not compare(rows, rows)['improved']
    assert compare(rows, [dict(seed=12, passed=True)])['improved']
    with pytest.raises(ValueError):
        compare(rows, [dict(seed=13, passed=True)])
    proposal = dict(candidate=2, training_level=3, cpu_steps=4)
    assert agent_plan(metrics, proposal)['level'] == 3
    for override in (dict(cpu_steps=100), dict(training_level=4), dict(device='cuda'), dict(gain=9000)):
        with pytest.raises(ValueError):
            agent_plan(metrics, proposal | override)
