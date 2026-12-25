from concurrent.futures import Future
from time import perf_counter

import numpy as np
import pytest

from humanoid_wbc.control.cpp_backend import CppBackend
from humanoid_wbc.simulation.runtime import RuntimeExperiment
from humanoid_wbc.tasks.motion import MotionExperiment


def test_native_balance_boundary_matches_reference_and_rejects_outside_cop():
    backend = CppBackend()
    rng = np.random.default_rng(43)
    low, high = np.array([-.035,-.07]), np.array([.095,.07])
    for _ in range(50):
        position,bias,d = rng.normal(0,.02,(3,2))
        cop = rng.uniform(low,high)
        expected = 14.2*(position-cop)-bias-d
        np.testing.assert_allclose(backend.com_task(14.2,position,cop,low,high,bias,d),expected)
    with pytest.raises(ValueError):
        backend.com_task(14.2,position,high+.01,low,high,bias,d)


def test_closed_loop_native_and_python_command_parity():
    reference = MotionExperiment('stand')
    native = MotionExperiment('stand',backend='cpp')
    for _ in range(100):
        reference.step()
        native.step()
        np.testing.assert_allclose(native.data.ctrl,reference.data.ctrl,atol=1e-7,rtol=1e-7)


@pytest.mark.parametrize('age,epoch',[(51,1),(0,0)])
def test_obsolete_async_plan_stops_before_actuation(age,epoch):
    e = RuntimeExperiment()
    e.pending = Future()
    e.request = (epoch,-age,e.planner,e.planner.paths,perf_counter())
    e.data.ctrl[:] = 1
    with pytest.raises(RuntimeError,match='Expired or superseded'):
        e.step()
    assert not e.handle and not e.worker
    assert not e.data.ctrl.any()
    with pytest.raises(RuntimeError,match='closed'):
        e.step()
    e.reset()
    assert e.pending is None and e.epoch == 2
    e.close()
