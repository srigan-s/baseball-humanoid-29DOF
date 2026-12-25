import numpy as np
import pytest

from humanoid_wbc.estimation.ball import BallFilter, StereoCamera, crossing


def test_irregular_ballistic_flight_and_crossing_covariance():
    k = BallFilter(acceleration_psd=0.)
    for t in [0., .013, .024, .06, .115]:
        p = [3-10*t, .2+t, 1+2*t-4.905*t*t]
        assert k.observe(t, p, .001)
    snapshot = k.state.copy()
    hit = k.intercept(0.)
    assert hit.time == pytest.approx(.3, abs=1e-5)
    np.testing.assert_allclose(hit.position, [0., .5, 1.15855], atol=1e-5)
    assert np.linalg.eigvalsh(hit.covariance).min() > 0
    assert hit.covariance[0, 2] < 0
    def output(state):
        time, point = crossing(k.time, state, 0., k.gravity)
        return np.r_[time, point[1:]]

    jac = np.column_stack([(output(snapshot+d)-output(snapshot-d))/2e-6
                           for d in np.eye(6)*1e-6])
    np.testing.assert_allclose(hit.covariance, jac@k.P@jac.T, atol=1e-14)
    assert crossing(k.time, np.r_[snapshot[:3], 1., 0., 0.], 0., k.gravity) is None
    np.testing.assert_array_equal(k.state, snapshot)
    assert k.intercept(2.) is None and k.intercept(0., horizon=.1) is None


def test_missing_frames_gating_and_reacquisition():
    k = BallFilter()
    assert not k.observe(0., None, .01)
    with pytest.raises(ValueError):
        k.observe(0., None, .01)
    assert k.intercept(0.) is None
    for t in [.01, .02, .03]:
        assert k.observe(t, [3-10*t, 0, 1-4.905*t*t], .01)
    before = k.P.trace()
    assert not k.observe(.07, None, .01)
    assert k.P.trace() > before
    x, p = k.predict(.08)
    assert not k.observe(.08, [0, 5, 10], .01)
    np.testing.assert_allclose(k.state, x)
    np.testing.assert_allclose(k.P, p)
    assert k.rejected == 1 and k.nis > k.gate
    assert k.observe(.09, [2.1, 0, 1-4.905*.09**2], .01)
    for t in [.09, .08, np.nan]:
        with pytest.raises(ValueError):
            k.observe(t, None, .01)
    with pytest.raises(ValueError):
        k.observe(.1, [np.nan, 1, 2], .01)


def test_stereo_geometry_and_pixel_updates():
    camera = StereoCamera()
    p = np.array([3.4, -.52, .83])
    np.testing.assert_allclose(camera.unproject(camera.project(p)), p)
    diff = np.column_stack([(camera.project(p+d)-camera.project(p-d))/2e-6
                            for d in np.eye(3)*1e-6])
    np.testing.assert_allclose(camera.jacobian(p), diff, atol=1e-6)
    with pytest.raises(ValueError):
        camera.unproject([1., 1., 2.])
    with pytest.raises(ValueError):
        camera.unproject([1.00001, 1., 2.])
    with pytest.raises(ValueError):
        camera.project([0., -5., 0.])
    k = BallFilter()
    for t in np.arange(0, .18, .01):
        pos = p+[-12*t, .4*t, t-4.905*t*t]
        assert k.observe(t, camera.project(pos), .7, camera)
        assert np.linalg.eigvalsh(k.P).min() > 0
    np.testing.assert_allclose(k.state[3:], [-12, .4, 1-9.81*t], atol=.01)
    assert k.intercept(.65).time == pytest.approx((p[0]-.65)/12, abs=.001)
