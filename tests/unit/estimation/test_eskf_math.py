import numpy as np
import pytest
from scipy.linalg import expm
from humanoid_wbc.estimation.eskf import ESKF,inject,contact_jacobian,process_jacobian
from humanoid_wbc.estimation.so3 import exp,log,right_jacobian


def create():
    return ESKF([0,0,.79],np.eye(3),[[0,.1,-.75],[0,-.1,-.75]])


def test_covariance_against_frozen_van_loan_solution():
    f=create()
    dt=.002
    gyro=np.array([.2,-.1,.3])
    accel=np.array([.5,-.3,9.81])
    F=process_jacobian(f.state,gyro,accel)
    densities=[f.config[k] for k in ('accel_density','gyro_density','gyro_bias_rw',
                                     'accel_bias_rw','anchor_rw','rejected_anchor_rw')]
    Q=np.diag(np.repeat([0.,*densities],3)**2)
    block=expm(dt*np.block([[F,Q],[np.zeros_like(F),-F.T]]))
    phi=block[:21,:21]
    expected=(phi@f.P+block[:21,21:])@phi.T
    f.propagate(gyro,accel,dt,(True,False))
    np.testing.assert_allclose(f.P,expected,atol=2e-11,rtol=1e-7)


def difference(a,b):
    return np.r_[b.p-a.p,b.v-a.v,log(a.r.T@b.r),b.bg-a.bg,b.ba-a.ba,(b.anchors-a.anchors).ravel()]


def test_stationary_gravity_and_bias_cancellation():
    f=create();f.state.bg[:]=[.01,-.02,.005];f.state.ba[:]=[.1,.05,-.02]
    for _ in range(500):f.propagate(f.state.bg,[0,0,9.81]+f.state.ba,.002)
    np.testing.assert_allclose(f.state.p,[0,0,.79],atol=1e-12)
    np.testing.assert_allclose(f.state.v,0,atol=1e-12)
    assert np.linalg.norm(f.state.q)==pytest.approx(1)


def test_known_rotation_and_specific_force():
    f=create()
    for _ in range(500):
        omega=np.array([0,0,.5]);force=f.state.r.T@[0,0,9.81]
        f.propagate(omega,force,.002)
    np.testing.assert_allclose(log(f.state.r),[0,0,.5],atol=1e-12)
    np.testing.assert_allclose(f.state.v,0,atol=1e-12)


def test_contact_jacobian_and_translation_yaw_gauges():
    f=create();f.state.r=exp([.1,-.2,.3]);r=np.array([.05,.12,-.72]);side=1
    h=contact_jacobian(f.state,r,side);s=f.state
    prediction=lambda state:state.p+state.r@r-state.anchors[side]
    numerical=np.zeros_like(h)
    for i in range(21):
        d=np.zeros(21);d[i]=1e-6
        numerical[:,i]=(prediction(inject(s,d))-prediction(inject(s,-d)))/2e-6
    np.testing.assert_allclose(h,numerical,atol=1e-9)
    translation=np.zeros((21,3));translation[:3]=np.eye(3);translation[15:18]=np.eye(3);translation[18:]=np.eye(3)
    np.testing.assert_allclose(h@translation,0,atol=1e-12)
    s.anchors[side]=s.p+s.r@r
    yaw=np.zeros(21);z=np.array([0,0,1.])
    yaw[:3]=np.cross(z,s.p);yaw[6:9]=s.r.T@z
    yaw[15:]=np.cross(z,s.anchors).ravel()
    np.testing.assert_allclose(h@yaw,0,atol=1e-12)


def test_process_jacobian_by_tangent_finite_difference():
    import copy
    f=create();f.state.r=exp([.1,-.15,.2]);f.state.v[:]=[.02,-.01,.03]
    gyro=np.array([.2,-.1,.05]);accel=np.array([.1,.2,9.6]);dt=1e-5;epsilon=1e-5
    s=f.state.copy();expected=process_jacobian(s,gyro-s.bg,accel-s.ba)
    nominal=copy.deepcopy(f);nominal.propagate(gyro,accel,dt)
    phi=np.zeros((21,21))
    for i in range(21):
        d=np.zeros(21);d[i]=epsilon
        plus=copy.deepcopy(f);minus=copy.deepcopy(f)
        plus.state=inject(s,d);minus.state=inject(s,-d)
        plus.propagate(gyro,accel,dt);minus.propagate(gyro,accel,dt)
        phi[:,i]=(difference(nominal.state,plus.state)-difference(nominal.state,minus.state))/(2*epsilon)
    np.testing.assert_allclose((phi-np.eye(21))/dt,expected,atol=2e-4)


def test_reset_jacobian_finite_difference():
    delta=np.array([.2,-.1,.3]);j=np.zeros((3,3));eps=1e-6
    for i in range(3):
        d=np.zeros(3);d[i]=eps
        j[:,i]=(log(exp(-delta)@exp(delta+d))-log(exp(-delta)@exp(delta-d)))/(2*eps)
    np.testing.assert_allclose(j,right_jacobian(delta),atol=1e-9)


def test_joseph_psd_correlated_anchors_and_rejection():
    f=create();feet=np.array([[0,.1,-.75],[0,-.1,-.75]])
    assert np.linalg.norm(f.P[:3,15:18])>0
    for i in range(500):
        f.propagate([.001,0,0],[.01,0,9.81],.002)
        if i%5==0:
            for side in range(2):f.correct_contact(feet[side],side)
    np.testing.assert_allclose(f.P,f.P.T,atol=1e-14)
    assert np.linalg.eigvalsh(f.P).min()>-1e-12
    assert np.linalg.norm(f.state.p-[0,0,.79])<.01
    anchors=f.state.anchors.copy();p=f.P.copy()
    assert not f.correct_contact([10,10,10],0)
    assert not f.correct_contact(feet[0],0,speed=1.)
    assert not f.correct_contact(feet[0],0,trusted=False)
    np.testing.assert_array_equal(f.P,p);np.testing.assert_array_equal(f.state.anchors,anchors)
    f.propagate([0,0,0],[0,0,9.81],.01,trusted=(False,False))
    assert np.trace(f.P)>np.trace(p)


@pytest.mark.parametrize('dt',[0,-.01,.1,np.nan])
def test_bad_timestep_rejected(dt):
    with pytest.raises(ValueError):create().propagate([0,0,0],[0,0,9.81],dt)
