import mujoco
import numpy as np
import pytest
from humanoid_wbc.simulation.model import load_model, reset_data, smoke, control_stride


def test_upstream_dimensions_and_actuator_semantics():
    model = load_model()
    data = reset_data(model)
    assert (model.nq, model.nv, model.nu) == (36, 35, 29)
    assert data.qpos[3:7] == pytest.approx([1, 0, 0, 0])
    assert np.all(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
    assert np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
    assert np.all(model.actuator_biasprm[:, 1] < 0)


def test_1000_step_smoke():
    result = smoke()
    assert result["finite_state"]
    assert result["simulated_seconds"] == pytest.approx(2.0)
    assert not result["standing_validated"]


def test_timestep_contract():
    assert control_stride(0.002, 0.01) == 5
    for dt in [0.005, -1, 0, float("nan")]:
        with pytest.raises(ValueError):
            control_stride(0.002, dt)
    with pytest.raises(ValueError):
        load_model(-1)
