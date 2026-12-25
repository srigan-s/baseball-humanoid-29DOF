import numpy as np
import pytest
from humanoid_wbc.control.force_allocator import ForceAllocator,foot_corners

def test_static_symmetry_and_reuse():
    a=ForceAllocator(foot_corners(),[0,0,.75])
    for mass in (35,40):
        r=a.solve([0,0,mass*9.81,0,0,0])
        assert r.status=="solved"
        np.testing.assert_allclose(r.forces[:,2],mass*9.81/8,atol=1e-5)
        assert r.residual<1e-4

def test_shifted_com_redistributes_load():
    r=ForceAllocator(foot_corners(),[0,.04,.75]).solve([0,0,343.35,0,0,0])
    assert r.status=="solved"
    assert r.forces[:4,2].sum()>r.forces[4:,2].sum()
    assert r.residual<1e-4

@pytest.mark.parametrize("wrench",[[0,0,-1,0,0,0],[1000,0,343.35,0,0,0],[0,0,2000,0,0,0],[0,0,343.35,1000,0,0]])
def test_infeasible_requests_have_no_force_fallback(wrench):
    r=ForceAllocator(foot_corners(),[0,0,.75]).solve(wrench)
    assert "infeasible" in r.status
    assert r.forces is None

def test_bad_inputs():
    with pytest.raises(ValueError): ForceAllocator(foot_corners(),[0,0,.75],mu=-1)
    with pytest.raises(ValueError): ForceAllocator(foot_corners(),[0,0,.75]).solve([np.nan]*6)
