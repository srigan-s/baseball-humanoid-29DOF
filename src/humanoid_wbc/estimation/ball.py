"""Timestamped world-frame projectile tracking. No simulator or launcher state."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Crossing:
    time: float
    position: np.ndarray
    covariance: np.ndarray  # Order: time, lateral Y, vertical Z.


@dataclass(frozen=True)
class StereoCamera:
    """Rectified pair facing world +Y; measurements are [u_left, u_right, v_left]."""
    origin: tuple[float, float, float] = (2.15, -4.65, 1.)
    focal_px: float = 900.
    baseline_m: float = .8

    def __post_init__(self):
        if (len(self.origin) != 3 or not np.isfinite([*self.origin, self.focal_px, self.baseline_m]).all()
                or self.focal_px <= 0 or self.baseline_m <= 0):
            raise ValueError('Invalid stereo calibration')

    def project(self, position):
        x, depth, z = np.subtract(position, self.origin)
        if depth <= 0:
            raise ValueError('Ball behind camera')
        half = self.baseline_m/2
        return self.focal_px/depth*np.array([x+half, x-half, -z])

    def jacobian(self, position):
        depth = position[1]-self.origin[1]
        h = np.array([[1., 0., 0.], [1., 0., 0.], [0., 0., -1.]])*self.focal_px
        h[:, 1] = -self.project(position)
        return h/depth

    def unproject(self, pixels):
        left, right, vertical = pixels
        if not np.isfinite(pixels).all() or left-right < 1.:
            raise ValueError('Stereo initialization requires at least one pixel of disparity')
        scale = self.baseline_m/(left-right)
        return self.origin+scale*np.array([.5*(left+right), self.focal_px, -vertical])


@dataclass(frozen=True)
class Observation:
    time: float
    value: np.ndarray | None
    sigma: float


def crossing(time, state, plane_x, gravity, horizon=.6):
    """Next incoming crossing, or None for receding, past or distant targets."""
    if not np.isfinite([time, plane_x, gravity, horizon]).all() or horizon <= 0:
        raise ValueError('Expected finite crossing inputs and positive horizon')
    if state[3] >= 0 or state[0] <= plane_x:
        return None
    dt = (plane_x-state[0])/state[3]
    if dt > horizon:
        return None
    p = state[:3]+state[3:]*dt
    p[2] -= .5*gravity*dt**2
    return time+dt, p


class BallFilter:
    """Linear ballistic KF, with optional nonlinear measurement projection."""

    def __init__(self, gravity=9.81, acceleration_psd=.04, gate=16.27):
        if (not np.isfinite([gravity, acceleration_psd, gate]).all()
                or min(gravity, acceleration_psd) < 0 or gate <= 0):
            raise ValueError('Invalid gravity, acceleration spectral density or gate')
        self.gravity, self.psd, self.gate = gravity, acceleration_psd, gate
        self.time = None
        self.last_frame = None
        self.state = self.P = None
        self.accepted = self.rejected = 0
        self.nis = None

    def predict(self, timestamp):
        """Return an independent forecast without advancing the observation clock."""
        if self.time is None:
            raise RuntimeError('No ball observation')
        if not np.isfinite(timestamp) or timestamp < self.time:
            raise ValueError('Cannot predict backward or to nonfinite time')
        dt = timestamp-self.time
        f = np.eye(6)
        f[:3, 3:] = dt*np.eye(3)
        state = f@self.state
        state[2] -= .5*self.gravity*dt**2
        state[5] -= self.gravity*dt
        q = self.psd*np.kron([[dt**3/3, dt**2/2], [dt**2/2, dt]], np.eye(3))
        covariance = f@self.P@f.T+q
        return state, .5*(covariance+covariance.T)

    def observe(self, timestamp, measurement, sigma, camera=None):
        """Process one 3-vector or missing frame. Sigma is per axis in m or pixels."""
        if (not np.isfinite(timestamp) or timestamp < 0
                or (self.last_frame is not None and timestamp <= self.last_frame)):
            raise ValueError('Ball timestamps must increase strictly')
        self.nis = None
        if measurement is None:
            self.last_frame = timestamp
            if self.time is not None:
                self.state, self.P = self.predict(timestamp)
                self.time = timestamp
            return False
        z = np.asarray(measurement, dtype=float)
        if z.shape != (3,) or not np.isfinite(z).all() or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError('Expected three finite observations and positive noise')
        noise = np.eye(3)*sigma**2
        if self.time is None:
            p = z if camera is None else camera.unproject(z)
            if camera is not None:
                inverse = np.linalg.solve(camera.jacobian(p), np.eye(3))
                noise = inverse@noise@inverse.T
            self.state = np.r_[p, np.zeros(3)]
            self.P = np.eye(6)*15.**2
            self.P[:3, :3] = noise
        else:
            x, p = self.predict(timestamp)
            h = np.eye(3, 6)
            expected = x[:3]
            if camera is not None:
                h[:, :3] = camera.jacobian(x[:3])
                expected = camera.project(x[:3])
            residual = z-expected
            innovation = h@p@h.T+noise
            self.nis = float(residual@np.linalg.solve(innovation, residual))
            if self.nis > self.gate:
                self.last_frame = timestamp
                self.time, self.state, self.P = timestamp, x, p
                self.rejected += 1
                return False
            gain = np.linalg.solve(innovation, h@p).T
            a = np.eye(6)-gain@h
            updated = a@p@a.T+gain@noise@gain.T
            self.state = x+gain@residual
            self.P = .5*(updated+updated.T)
        self.accepted += 1
        self.last_frame = self.time = timestamp
        return True

    def intercept(self, plane_x, horizon=.6):
        if self.accepted < 2:
            return None
        hit = crossing(self.time, self.state, plane_x, self.gravity, horizon)
        if hit is None:
            return None
        t, position = hit
        x, covariance = self.predict(t)
        # A longitudinal error shifts both arrival time and transverse position.
        vx, vy, vz = x[3:]
        j = np.array([[-1/vx, 0, 0], [-vy/vx, 1, 0], [-vz/vx, 0, 1]])
        return Crossing(t, position, j@covariance[:3, :3]@j.T)
