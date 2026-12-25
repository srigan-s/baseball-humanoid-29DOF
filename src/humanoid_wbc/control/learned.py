"""Frozen, CPU-only M13 inference. No pickle or runtime torch dependency."""
import json

import numpy as np

from .disturbance import DisturbanceObserver
from ..simulation.model import ROOT


CHECKPOINT = ROOT/'configs/residual.json'


class ResidualFeatures:
    def __init__(self):
        self.fast = DisturbanceObserver(time_constant=.025)
        self.slow = DisturbanceObserver(time_constant=.16)

    def update(self, now, velocity, previous_prediction):
        fast = self.fast.update(now, velocity, previous_prediction)
        slow = self.slow.update(now, velocity, previous_prediction)
        prediction = np.zeros(2) if previous_prediction is None else previous_prediction
        return np.r_[velocity, prediction, fast, slow]


class LearnedCorrection:
    def __init__(self, path=CHECKPOINT):
        checkpoint = json.loads(path.read_text())
        if checkpoint['format'] != 'com-residual-v1':
            raise ValueError('Unsupported residual checkpoint')
        shapes = {'mean':(8,), 'scale':(8,), 'w1':(16,8), 'b1':(16,), 'w2':(2,16), 'b2':(2,)}
        for key, shape in shapes.items():
            value = np.asarray(checkpoint[key], float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid checkpoint field: {key}')
            setattr(self, key, value)
        if np.any(self.scale <= 0):
            raise ValueError('Positive feature scales required')
        self.features = ResidualFeatures()
        self.estimate = np.zeros(2)
        self.fallbacks = 0

    def predict(self, features):
        z = (features-self.mean)/self.scale
        if not np.isfinite(z).all() or np.max(np.abs(z)) > 6:
            return None
        value = self.w2 @ np.tanh(self.w1@z+self.b1)+self.b2
        if not np.isfinite(value).all():
            return None
        return value/max(1.,np.linalg.norm(value)/.3)

    def update(self, now, velocity, previous_prediction):
        features = self.features.update(now,velocity,previous_prediction)
        value = self.predict(features) if previous_prediction is not None else np.zeros(2)
        if value is None:
            self.fallbacks += 1
            value = np.zeros(2)
        self.estimate = value
        return value.copy()
