"""Discrete LQR for a declared per-sample quadratic state/input cost."""
import numpy as np
from scipy.linalg import solve_discrete_are


def discrete_lqr(a, b, q, r):
    a, b, q, r = [np.asarray(x, dtype=float) for x in (a, b, q, r)]
    if a.ndim != 2 or a.shape[0] != a.shape[1] or b.ndim != 2 or b.shape[0] != a.shape[0]:
        raise ValueError("Inconsistent state/input matrices")
    if q.shape != a.shape or r.shape != (b.shape[1], b.shape[1]):
        raise ValueError("Inconsistent cost matrix dimensions")
    if not all(np.isfinite(x).all() for x in (a, b, q, r)):
        raise ValueError("LQR matrices must be finite")
    if not np.allclose(q, q.T) or not np.allclose(r, r.T) or np.linalg.eigvalsh(q).min() < 0 or np.linalg.eigvalsh(r).min() <= 0:
        raise ValueError("Q must be symmetric PSD and R symmetric positive definite")
    p = solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    return gain, p, np.linalg.eigvals(a - b @ gain)
