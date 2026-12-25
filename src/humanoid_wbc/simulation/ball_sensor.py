"""Synthetic centroid observations. Only this adapter needs a true ball position."""
import numpy as np

from ..estimation.ball import Observation, StereoCamera


class BallSensor:
    period_ms = 10

    def __init__(self, seed, *, stereo=False, degraded=False):
        self.camera = StereoCamera() if stereo else None
        self.sigma = .7 if stereo else .01
        self.degraded = degraded
        # Separate pitch, dropout and noise draws. Share dropout across modalities.
        self.missing = np.random.default_rng([seed, 16, 0])
        self.noise = np.random.default_rng([seed, 16, 2 if stereo else 1])

    def sample(self, timestamp, position):
        frame = round(timestamp*1000/self.period_ms)
        noise = self.noise.normal(0., self.sigma, 3)
        if self.degraded:
            if frame in (8, 9) or (frame > 6 and self.missing.random() < .1):
                return Observation(timestamp, None, self.sigma)
            if frame == 6:
                noise[0] += 30*self.sigma
        z = self.camera.project(position) if self.camera else np.asarray(position)
        return Observation(timestamp, z+noise, self.sigma)
