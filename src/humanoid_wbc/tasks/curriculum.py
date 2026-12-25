"""Disjoint scenario banks; no policy or controller mutation."""
import numpy as np

from ..simulation.batting import Pitch


def scenario(level, split, index):
    if not 1 <= level <= 8 or not 0 <= index < 10000:
        raise ValueError('Expected level 1..8 and index 0..9999')
    offset = {'train': 0, 'validation': 20000, 'final': 40000}[split]
    seed = offset+index
    if level == 1:
        return seed, None
    rng = np.random.default_rng([seed, level, 22])
    speed = 1.25
    if level >= 4:
        speed = rng.uniform(1.18, 1.32)
    if level == 8 and split == 'final':
        speed = rng.choice([rng.uniform(1.14, 1.18), rng.uniform(1.32, 1.38)])
    height = rng.uniform(1.52, 1.58) if level >= 3 else 1.55
    lateral = rng.uniform(-.015, .015) if level >= 5 else 0.
    mass = rng.uniform(.95, 1.05) if level >= 7 else 1.
    friction = rng.uniform(.85, 1.15) if level >= 7 else 1.
    if level == 8:
        lateral *= 1.5
        height += rng.uniform(-.025, .025)
    return seed, Pitch(float(speed), height, lateral, level >= 6, mass, friction)


def promoted(rows):
    return (len(rows) >= 4 and sum(r['passed'] for r in rows)/len(rows) >= .75
            and not any(r['fell'] or r['joint_violation'] or r['torque_violation'] for r in rows))
