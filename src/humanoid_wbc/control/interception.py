"""Bounded slow-pitch search. No launcher parameters or simulator state."""
from dataclasses import dataclass

import numpy as np

from .grip import GRASPS, READY, SPEED
from ..estimation.so3 import exp


@dataclass(frozen=True)
class Plan:
    start: float
    contact: float
    lateral: float
    angle: float
    sigma: float


def feasible(motion, plan, com):
    """Local arm screening at ready; the incremental QP remains authoritative."""
    if abs(plan.lateral) > .012 or not (-.025 < com[0] < .085 and abs(com[1]) < .055):
        return False
    j, _ = motion.linearize(READY)
    inverse = np.linalg.pinv(j)
    previous = np.zeros(14)
    for angle, length in ((plan.angle-.12, motion.windup), (plan.angle+.08, motion.duration)):
        rot = exp([0., angle, 0.])
        # Barrel must remain forward of the head throughout this monotone arc.
        if READY.position[0]+.84*np.sin(angle) < .22:
            return False
        twists = [np.r_[(rot-np.eye(3))@READY.rotation@g.position+[0., plan.lateral, 0.],
                        0., angle, 0.] for g in GRASPS.values()]
        dq = inverse@np.concatenate(twists)
        q = motion.plan.qpos[motion.q]+dq
        peak = np.max(abs(dq-previous))
        if (np.any(q < motion.lower) or np.any(q > motion.upper)
                or 1.875*peak/length > SPEED or 5.774*peak/length**2 > 18.):
            return False
        previous = dq
    return True


def intercept(filter_, now, plane, motion, com):
    best = None
    cost = np.inf
    for angle in (.05, .06, .07):
        crossing = filter_.intercept(plane+.675*(angle-.06), horizon=1.1)
        if crossing is None:
            continue
        _, y, z = crossing.position
        sigma_t, sigma_y, sigma_z = np.sqrt(crossing.covariance.diagonal())
        start = crossing.time-motion.windup-.55*motion.duration
        # Stay on the barrel, inside the screened double-support stroke family.
        if (start < now or start > .55 or abs(y)+sigma_y > .055
                or not 1.43 < z < 1.67 or sigma_t > .025 or sigma_z > .11):
            continue
        score = ((z-1.55)/.1)**2+((angle-.06)/.01)**2*.08+(sigma_y/.05)**2
        # Aim at the nearest edge of the one-sigma interval. Chasing lateral
        # noise during the short windup can unload a foot before the swing.
        lateral = np.sign(y)*max(0., abs(y)-sigma_y)
        candidate = Plan(start, crossing.time, float(np.clip(lateral, -.012, .012)), angle, sigma_y)
        if score < cost and feasible(motion, candidate, com):
            cost = score
            best = candidate
    return best
