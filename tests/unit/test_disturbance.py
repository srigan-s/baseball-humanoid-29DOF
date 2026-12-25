import numpy as np
import pytest

from humanoid_wbc.control.disturbance import DisturbanceObserver


def test_known_prediction_and_step_disturbance():
    observer = DisturbanceObserver()
    v = np.zeros(2)
    observer.update(0.,v,None)
    for i in range(1,151):
        prediction = np.array([np.sin(i*.1),-.2])
        v += .01*(prediction + (np.array([.12,-.08]) if i > 50 else 0.))
        estimate = observer.update(i*.01,v,prediction)
        if i <= 50:
            np.testing.assert_allclose(estimate,0.,atol=1e-12)
    np.testing.assert_allclose(estimate,[.12,-.08],atol=1e-6)


def test_noise_attenuation_and_radial_saturation():
    observer = DisturbanceObserver()
    observer.update(0.,[0.,0.],None)
    for i in range(1,101):
        value = observer.update(i*.01,[.001*(-1)**i,0.],[0.,0.])
        assert np.linalg.norm(value) < .025
    value = observer.update(1.01,[3.,4.],[0.,0.])
    assert np.linalg.norm(value) == pytest.approx(.3)
    assert value[1] > value[0] > 0


@pytest.mark.parametrize('now,velocity,prediction,error',[
    (0.,[0,0],[0,0],RuntimeError), (.03,[0,0],[0,0],RuntimeError),
    (.01,[np.nan,0],[0,0],ValueError), (.01,[0,0],[0,np.inf],ValueError)])
def test_bad_sample_does_not_advance_observer(now,velocity,prediction,error):
    observer = DisturbanceObserver()
    observer.update(0.,[0,0],None)
    with pytest.raises(error):
        observer.update(now,velocity,prediction)
    np.testing.assert_array_equal(observer.update(.01,[0,0],[0,0]),[0,0])
