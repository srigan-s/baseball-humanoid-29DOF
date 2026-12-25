import numpy as np


def quintic_blend(time_s: float, duration_s: float) -> tuple[float, float]:
    """Rest-to-rest interpolation factor and its time derivative."""
    if not np.isfinite([time_s, duration_s]).all() or duration_s <= 0:
        raise ValueError("Finite time and positive duration required")
    s = np.clip(time_s / duration_s, 0, 1)
    return float(10*s**3 - 15*s**4 + 6*s**5), float((30*s**2 - 60*s**3 + 30*s**4) / duration_s)
