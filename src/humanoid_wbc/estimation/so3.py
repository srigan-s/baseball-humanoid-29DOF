"""Right-error SO(3) operations; public quaternion convention is wxyz."""
import numpy as np
from scipy.spatial.transform import Rotation


def skew(v):
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp(v):
    return Rotation.from_rotvec(np.asarray(v, dtype=float)).as_matrix()


def log(r):
    return Rotation.from_matrix(r).as_rotvec()


def quaternion(r):
    xyzw = Rotation.from_matrix(r).as_quat()
    q = xyzw[[3, 0, 1, 2]]
    return q if q[0] >= 0 else -q


def right_jacobian(v):
    v = np.asarray(v, dtype=float)
    angle = np.linalg.norm(v)
    k = skew(v)
    if angle < 1e-6:
        return np.eye(3) - .5*k + (k@k)/6
    return np.eye(3) - (1-np.cos(angle))/angle**2*k + (angle-np.sin(angle))/angle**3*(k@k)


def normalize_rotation(r):
    return Rotation.from_matrix(r).as_matrix()
