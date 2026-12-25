from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from humanoid_wbc.control.balance import BalancePlanner
from humanoid_wbc.simulation.estimated import EstimatedExperiment


def test_support_box_is_inside_nominal_hull():
    e = EstimatedExperiment()
    core = e.feedback.core
    planner = BalancePlanner('mpc', core.com_reference)
    hull = ConvexHull(e.feedback.data.site_xpos[core.sites, :2])
    for corner in product(*zip(planner.lower, planner.upper)):
        assert np.all(hull.equations[:, :2] @ corner + hull.equations[:, 2] < 0)


def test_planar_zoh_and_receding_horizon():
    planner = BalancePlanner('mpc', [0, 0, .7])
    x = np.array([.012, -.009, .005, -.003])
    p = np.array([.03, -.02])
    w = np.sqrt(9.81/.7)
    c, s = np.cosh(w*planner.dt), np.sinh(w*planner.dt)
    expected = np.r_[p+c*(x[:2]-p)+s*x[2:]/w, w*s*(x[:2]-p)+c*x[2:]]
    np.testing.assert_allclose(planner.A@x + planner.B@p, expected)
    for k in range(50):
        planner.acceleration(k*planner.dt, x[:2], x[2:])
        assert planner.records[-1]['feasible']
        assert np.all((planner.lower <= planner.cop) & (planner.cop <= planner.upper))
        x = planner.A@x + planner.B@planner.cop
    assert np.linalg.norm(x) < .001


def test_saturation_hold_and_rejected_solve(monkeypatch):
    planner = BalancePlanner('mpc', [0, 0, .7])
    planner.acceleration(0., np.array([.1, -.1]), np.zeros(2))
    assert planner.records[-1]['feasible']
    np.testing.assert_allclose(planner.cop, [.095, -.07], atol=5e-6)
    rejected = SimpleNamespace(info=SimpleNamespace(status='primal infeasible', iter=10,
                                                    solve_time=.001), x=None)
    monkeypatch.setattr(planner.solver, 'solve', lambda **kwargs: rejected)
    planner.acceleration(.01, np.zeros(2), np.zeros(2))
    assert len(planner.records) == 1
    planner.acceleration(.04, np.array([-.1, .1]), np.zeros(2))
    assert not planner.records[-1]['feasible']
    np.testing.assert_allclose(planner.cop, [-.035, .07])
    with pytest.raises(ValueError, match='Nonfinite'):
        planner.acceleration(.05, np.array([np.nan, 0]), np.zeros(2))
    with pytest.raises(ValueError, match='support'):
        BalancePlanner('mpc', [.2, 0, .7])
