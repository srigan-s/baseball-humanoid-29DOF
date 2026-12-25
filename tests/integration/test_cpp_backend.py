import numpy as np
import pytest
from humanoid_wbc.control.cpp_backend import CppBackend
from humanoid_wbc.control.lipm import LIPM,cop_command,simulate_axis
from humanoid_wbc.kinematics.fk import planar_fk
from humanoid_wbc.simulation.model import ROOT

@pytest.fixture(scope='module')
def cpp():
    if not (ROOT/'build/cpp').exists():pytest.skip('Optional C++ core not built; configure/build CMake to run parity checks')
    return CppBackend()

@pytest.mark.parametrize('state,reference', [([.02,0],0),([.3,0],0),([-.3,.2],0),([.03,0],.03)])
def test_feedback_parity(cpp,state,reference):
    gain=np.array([[-4.04875141668,-1.2050783182343452]]);bounds=[-.12,.12]
    a=cop_command(state,reference,gain,bounds);b=cpp.cop_command(state,reference,gain,bounds)
    assert b[0]==pytest.approx(a[0],abs=1e-13)
    assert b[1]==a[1]

@pytest.mark.parametrize('q', [[0,0],[.3,-.8],[1.2,.7],[-2,1]])
def test_fk_parity(cpp,q):
    np.testing.assert_allclose(cpp.planar_fk(q),planar_fk(q),atol=1e-13)

@pytest.mark.parametrize('controlled',[False,True])
def test_full_rollout_parity(cpp,controlled):
    model=LIPM();gain=np.array([[-4.04875141668,-1.2050783182343452]])
    kwargs=dict(duration=3.,delta_velocity=.04,controlled=controlled)
    reference=simulate_axis(model,[.02,0],gain,[-.12,.12],**kwargs)
    actual=simulate_axis(model,[.02,0],gain,[-.12,.12],backend='cpp',**kwargs)
    for key in ('state','cop','time'):np.testing.assert_allclose(actual[key],reference[key],atol=1e-10,rtol=1e-12)
    np.testing.assert_array_equal(actual['clipped'],reference['clipped'])

def test_seeded_step_parity(cpp):
    rng=np.random.default_rng(7)
    for _ in range(100):
        model=LIPM(height=rng.uniform(.4,1.2),dt=rng.uniform(.001,.03))
        state=rng.normal(size=2);cop=rng.uniform(-.12,.12)
        a,b=model.discrete_matrices()
        np.testing.assert_allclose(cpp.step(model,state,cop),a@state+b[:,0]*cop,atol=1e-12)

def test_bad_inputs_rejected(cpp):
    with pytest.raises(ValueError):cpp.cop_command([0,0],.3,[[-4,-1]],[-.1,.1])
    with pytest.raises(ValueError):cpp.cop_command([np.nan,0],0,[[-4,-1]],[-.1,.1])
    with pytest.raises(ValueError):cpp.cop_command([0,0],0,[-4,-1],[-.1,.1])
    with pytest.raises(ValueError):cpp.planar_fk([0,0],[1,-1])
    with pytest.raises(RuntimeError):cpp.step(LIPM(dt=1000),[1,0],0)

def test_missing_library_is_explicit(tmp_path):
    with pytest.raises(RuntimeError,match=r'C\+\+ core missing'):CppBackend(tmp_path/'missing.dylib')
