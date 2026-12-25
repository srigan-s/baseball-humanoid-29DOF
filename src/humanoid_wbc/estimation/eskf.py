"""Right-multiplicative ESKF, with two retained correlated foot anchors.

Error ordering: dp,dv,dtheta,dbg,dba,dc_left,dc_right. Units SI.
This module has no simulator imports or access to simulation truth.
"""
from dataclasses import dataclass
import numpy as np
from .so3 import exp, skew, right_jacobian, quaternion, normalize_rotation


@dataclass
class State:
    p: np.ndarray
    v: np.ndarray
    r: np.ndarray
    bg: np.ndarray
    ba: np.ndarray
    anchors: np.ndarray

    def copy(self):
        return State(*(x.copy() for x in (self.p, self.v, self.r, self.bg, self.ba, self.anchors)))

    @property
    def q(self):
        return quaternion(self.r)


def process_jacobian(state, omega, force):
    f = np.zeros((21, 21))
    f[:3, 3:6] = np.eye(3)
    f[3:6, 6:9] = -state.r @ skew(force)
    f[3:6, 12:15] = -state.r
    f[6:9, 6:9] = -skew(omega)
    f[6:9, 9:12] = -np.eye(3)
    return f


def contact_jacobian(state, relative, side):
    h = np.zeros((3, 21))
    h[:, :3] = np.eye(3)
    h[:, 6:9] = -state.r @ skew(relative)
    h[:, 15+3*side:18+3*side] = -np.eye(3)
    return h


def inject(state, error):
    result = state.copy()
    result.p += error[:3]
    result.v += error[3:6]
    result.r = state.r @ exp(error[6:9])
    result.bg += error[9:12]
    result.ba += error[12:15]
    result.anchors += error[15:].reshape(2, 3)
    return result


class ESKF:
    def __init__(self, position, rotation, relative_feet, *, config=None):
        self.config = dict(gyro_density=2e-4, accel_density=.003,
                           gyro_bias_rw=2e-5, accel_bias_rw=2e-4,
                           contact_std=.002, anchor_rw=2e-5, rejected_anchor_rw=.002,
                           nis_gate=16.27, slip_gate=.15)
        if config:
            unknown = set(config)-set(self.config)
            if unknown:
                raise ValueError(f'Unknown filter parameters: {unknown}')
            self.config.update(config)
        if any(not np.isfinite(x) or x <= 0 for x in self.config.values()):
            raise ValueError('Filter parameters must be finite and positive')
        p, r, feet = np.asarray(position, float), np.asarray(rotation, float), np.asarray(relative_feet, float)
        if p.shape != (3,) or r.shape != (3, 3) or feet.shape != (2, 3):
            raise ValueError('Bad initialization dimensions')
        if not all(np.isfinite(x).all() for x in (p,r,feet)) or not np.allclose(r.T@r,np.eye(3),atol=1e-8) or np.linalg.det(r)<0:
            raise ValueError('Initialization must be finite with an SO(3) rotation')
        self.state = State(p.copy(), np.zeros(3), r.copy(), np.zeros(3), np.zeros(3), p+(r@feet.T).T)
        core = np.diag(np.array([.005]*3+[.02]*3+[.01]*3+[.003]*3+[.04]*3)**2)
        augmentation = np.zeros((21,15)); augmentation[:15] = np.eye(15)
        for side in range(2):
            augmentation[15+side*3:18+side*3,:3] = np.eye(3)
            augmentation[15+side*3:18+side*3,6:9] = -r@skew(feet[side])
        self.P = augmentation@core@augmentation.T
        self.P[15:,15:] += np.eye(6)*self.config['contact_std']**2
        self.time = 0.
        self.nis = []
        self.accepted = 0
        self.rejected = 0

    def propagate(self, gyro, accel, dt, trusted=(True, True)):
        gyro, accel = np.asarray(gyro,float), np.asarray(accel,float)
        if gyro.shape!=(3,) or accel.shape!=(3,) or not np.isfinite([*gyro,*accel,dt]).all() or not 0 < dt <= .02:
            raise ValueError('Finite IMU and 0 < dt <= 0.02 required')
        s = self.state; cfg = self.config
        omega, force = gyro-s.bg, accel-s.ba
        f = process_jacobian(s, omega, force)
        qc = np.zeros((21,21))
        qc[3:6,3:6] = np.eye(3)*cfg['accel_density']**2
        qc[6:9,6:9] = np.eye(3)*cfg['gyro_density']**2
        qc[9:12,9:12] = np.eye(3)*cfg['gyro_bias_rw']**2
        qc[12:15,12:15] = np.eye(3)*cfg['accel_bias_rw']**2
        for side in range(2):
            density = cfg['anchor_rw'] if trusted[side] else cfg['rejected_anchor_rw']
            qc[15+side*3:18+side*3,15+side*3:18+side*3] = np.eye(3)*density**2
        identity = np.eye(21)
        f2 = f@f
        phi = identity+f*dt+.5*f2*dt*dt
        qd = np.zeros_like(qc)
        for t in (dt*(.5-.5/np.sqrt(3)), dt*(.5+.5/np.sqrt(3))):
            transition=identity+f*t+.5*f2*t*t
            qd += .5*dt*(transition@qc@transition.T)
        self.P = phi@self.P@phi.T+qd
        acceleration=s.r@exp(.5*omega*dt)@force+np.array([0.,0.,-9.81])
        s.p += s.v*dt+.5*acceleration*dt*dt
        s.v += acceleration*dt
        s.r = normalize_rotation(s.r@exp(omega*dt))
        self.P=.5*(self.P+self.P.T)
        self.time += dt
        if not np.isfinite(self.P).all() or not np.isfinite(s.p).all():
            raise RuntimeError('Nonfinite filter propagation')

    def correct_contact(self, relative, side, *, trusted=True, speed=0., covariance=None):
        relative=np.asarray(relative,float)
        if side not in (0,1) or relative.shape!=(3,) or not np.isfinite(relative).all() or not np.isfinite(speed):
            raise ValueError('Invalid contact correction')
        if not trusted or abs(speed)>self.config['slip_gate']:
            self.rejected+=1
            return False
        s=self.state
        h=contact_jacobian(s,relative,side)
        residual=s.anchors[side]-(s.p+s.r@relative)
        noise=np.eye(3)*self.config['contact_std']**2
        if covariance is not None:
            covariance=np.asarray(covariance,float)
            if covariance.shape!=(3,3) or not np.isfinite(covariance).all() or not np.allclose(covariance,covariance.T) or np.linalg.eigvalsh(covariance).min() < -1e-12:
                raise ValueError('Measurement covariance must be PSD')
            noise += covariance
        innovation=h@self.P@h.T+noise
        nis=float(residual@np.linalg.solve(innovation,residual))
        self.nis.append(nis)
        if nis>self.config['nis_gate']:
            self.rejected+=1
            return False
        gain=np.linalg.solve(innovation,(self.P@h.T).T).T
        delta=gain@residual
        a=np.eye(21)-gain@h
        updated=a@self.P@a.T+gain@noise@gain.T
        reset=np.eye(21);reset[6:9,6:9]=right_jacobian(delta[6:9])
        self.state=inject(s,delta)
        self.P=reset@updated@reset.T
        self.P=.5*(self.P+self.P.T)
        self.accepted+=1
        return True
