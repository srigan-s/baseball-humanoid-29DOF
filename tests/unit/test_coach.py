import pytest

from humanoid_wbc.tasks.coach import MissingCurriculum, agent_plan, compare, experiment, select


def test_coach_requires_completed_curriculum_before_loading_policies(tmp_path):
    with pytest.raises(MissingCurriculum, match='learning.json'):
        experiment(tmp_path, 'diagnostic', 2)
    metrics = tmp_path/'learning.json'
    metrics.write_text('{"stages":[]}')
    with pytest.raises(MissingCurriculum, match='No completed curriculum'):
        experiment(tmp_path, 'diagnostic', 2)
    metrics.write_text('{"stages":[{"level":2,"trials":[],"promoted":false}]}')
    with pytest.raises(MissingCurriculum, match='level-2.zip'):
        experiment(tmp_path, 'diagnostic', 2)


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
