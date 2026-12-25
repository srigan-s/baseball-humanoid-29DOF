"""Independent two-link planar FK reference using homogeneous transforms."""
import numpy as np


def planar_fk(q, lengths=(0.4, 0.3)) -> np.ndarray:
    angles, lengths = np.asarray(q, dtype=float), np.asarray(lengths, dtype=float)
    if angles.shape != lengths.shape or angles.ndim != 1 or not len(angles):
        raise ValueError("Provide one angle per link")
    if not np.isfinite(angles).all() or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Angles must be finite and lengths positive")
    transform = np.eye(4)
    for theta, length in zip(angles, lengths):
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        translation = np.eye(4)
        translation[0, 3] = length
        transform = transform @ rotation @ translation
    return transform
