"""Horizontal CoM acceleration mismatch, in local-world m/s²."""
import numpy as np


class DisturbanceObserver:
    def __init__(self, time_constant=.08, bound=.3, max_gap=.025):
        params = [time_constant, bound, max_gap]
        if not np.isfinite(params).all() or min(params) <= 0:
            raise ValueError('Positive finite observer parameters required')
        self.time_constant = time_constant
        self.bound = bound
        self.max_gap = max_gap
        self.time = None
        self.estimate = np.zeros(2)

    def update(self, now, velocity, previous_prediction):
        velocity = np.asarray(velocity, float)
        if not np.isfinite(now) or velocity.shape != (2,) or not np.isfinite(velocity).all():
            raise ValueError('Invalid CoM velocity or time')
        if self.time is not None:
            dt = now-self.time
            if not 0 < dt <= self.max_gap:
                raise RuntimeError('Stale or nonmonotonic CoM sample')
            prediction = np.asarray(previous_prediction, float)
            if prediction.shape != (2,) or not np.isfinite(prediction).all():
                raise ValueError('Invalid previous CoM prediction')
            residual = (velocity-self.velocity)/dt - prediction
            alpha = -np.expm1(-dt/self.time_constant)
            candidate = self.estimate + alpha*(residual-self.estimate)
            if not np.isfinite(candidate).all():
                raise RuntimeError('Nonfinite disturbance estimate')
            self.estimate = candidate / max(1., np.linalg.norm(candidate)/self.bound)
        self.time = now
        self.velocity = velocity.copy()
        return self.estimate.copy()
