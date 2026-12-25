"""Paired M11 plant perturbations. Only the evaluator knows the injected load."""
from collections import deque

import mujoco
import numpy as np

from ..control.balance import BalancePlanner
from ..control.disturbance import DisturbanceObserver
from ..simulation.estimated import EstimatedExperiment
from ..telemetry.files import write_json


CASES = ('nominal', 'payload', 'friction', 'gain', 'delay', 'push', 'stress')


class PerturbedPlant(EstimatedExperiment):
    def __init__(self, case, seed, compensate):
        if case not in CASES:
            raise ValueError('Unknown disturbance')
        self.compensate = compensate
        self.delay_ticks = 0
        super().__init__(seed=seed)
        rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        self.force = np.zeros(2)
        self.parameters = {}
        torso = m.body('torso_link').id
        if case == 'payload':
            # Point mass at the torso inertial origin: no added rotational inertia.
            mass = rng.uniform(.1,.5)
            m.body_mass[torso] += mass
            mujoco.mj_setConst(m,d)
            self.parameters['payload_kg'] = mass
            self.reset()
        elif case == 'friction':
            mu = rng.uniform(.4,.6)
            # Equal-priority MuJoCo contacts mix sliding friction by maximum.
            m.geom('floor').friction[0] = mu
            for side in ('left','right'):
                for i in range(4):
                    m.geom(f'{side}_contact_{i}').friction[0] = mu
            self.parameters['sliding_friction'] = mu
        elif case == 'gain':
            gain = rng.uniform(.96,.99)
            m.actuator_gainprm[:,0] *= gain
            self.parameters['gain'] = gain
        elif case == 'delay':
            self.delay_ticks = int(rng.integers(1,4))
            self.parameters['delay_s'] = self.delay_ticks*m.opt.timestep
            self.reset()
        elif case in ('push','stress'):
            angle = rng.uniform(0,2*np.pi)
            magnitude = 15. if case == 'stress' else rng.uniform(4.,8.)
            self.force = magnitude*np.array([np.cos(angle),np.sin(angle)])
            self.parameters['push_xy_n'] = self.force.tolist()
        mujoco.mj_forward(m,d)

    def reset(self):
        super().reset()
        core = self.feedback.core
        core.balance = BalancePlanner('mpc', core.com_reference)
        if self.compensate:
            core.observer = DisturbanceObserver()
        self.queue = deque(np.zeros(self.model.nu) for _ in range(self.delay_ticks))
        self.held_command = self.data.ctrl.copy()

    def _advance_plant(self):
        if not self.delay_ticks:
            return super()._advance_plant()
        # Delay the held command at physics rate, not just at controller ticks.
        if self.step_count%5 == 0:
            self.held_command = self.data.ctrl.copy()
        self.queue.append(self.held_command)
        self.data.ctrl[:] = self.queue.popleft()
        super()._advance_plant()


def trial(case, seed, compensate, *, learned=False):
    if learned and compensate:
        raise ValueError('Choose either observer or learned compensation')
    e = PerturbedPlant(case, seed, compensate)
    m, d, core = e.model, e.data, e.feedback.core
    if learned:
        from ..control.learned import LearnedCorrection
        core.observer = LearnedCorrection()
    pelvis = m.body('pelvis').id
    applied = d.body('torso_link').xfrc_applied
    dt = m.opt.timestep
    event_end = 1.2 if case in ('push','stress') else 0.
    rows, estimate_errors = [], []
    failure = None
    fell = False
    try:
        for tick in range(round(4./dt)):
            active = 1. <= tick*dt < event_end
            applied[:2] = e.force if active else 0.
            e.step()
            mujoco.mj_subtreeVel(m,d)
            error = np.linalg.norm(d.subtree_com[pelvis,:2]-core.com_reference[:2])
            speed = np.linalg.norm(d.subtree_linvel[pelvis,:2])
            tilt = np.arccos(np.clip(d.body('torso_link').xmat[8],-1.,1.))
            slip = np.linalg.norm(d.site_xpos[core.sites,:2]-e.truth_initial_feet[:,:2],axis=1).max()
            rows.append((d.time,error,speed,tilt,slip,np.mean(d.actuator_force**2)))
            # A velocity increment at t measures the interval ending at t.
            if 1. < tick*dt <= event_end and tick%5 == 0:
                estimate = core.observer.estimate if core.observer is not None else np.zeros(2)
                estimate_errors.append(np.linalg.norm(estimate-e.force/m.body_mass.sum()))
            if d.qpos[2] < .55 or tilt > .5:
                failure, fell = 'Observed fall threshold', True
                break
    except (RuntimeError, ValueError) as exc:
        failure = str(exc)
    finally:
        applied[:] = 0.
    result = dict(case=case, seed=seed, mode='observer' if compensate else 'fixed',
                  parameters=e.parameters, completed=failure is None, failure=failure,
                  observed_fall=fell, simulated_s=float(d.time), settled_s=None,
                  recovered=False, push_rmse_m_s2=None)
    if estimate_errors:
        result['push_rmse_m_s2'] = float(np.sqrt(np.mean(np.square(estimate_errors))))
    if learned:
        result.update(mode='learned',fallbacks=core.observer.fallbacks)
    if rows:
        times, errors, speeds, tilts, slips, effort = np.array(rows).T
        result.update(com_rmse_m=float(np.sqrt(np.mean(errors**2))),
                      peak_error_m=float(errors.max()), peak_tilt_rad=float(tilts.max()),
                      max_slip_m=float(slips.max()), torque_rms_nm=float(np.sqrt(effort.mean())))
        # Settling requires staying in-band through the end, not just a first crossing.
        outside = np.flatnonzero((times < event_end-1e-9) | (errors > .005) | (speeds > .01))
        start = outside[-1]+1 if outside.size else 0
        if (not failure and start < len(times) and times[-1]-times[start] >= .5-1e-9
                and slips.max() < .02):
            result.update(recovered=True, settled_s=max(0.,float(times[start]-event_end)))
    return result


def benchmark(output, seeds, seed_start):
    if seeds < 1:
        raise ValueError('Positive seed count required')
    rows, summary = [], []
    for case in CASES:
        for compensate in (False,True):
            group = [trial(case,seed,compensate) for seed in range(seed_start,seed_start+seeds)]
            rows.extend(group)
            completed = [r for r in group if r['completed']]
            item = dict(case=case, mode=group[0]['mode'], completed=len(completed),
                        failures=[dict(seed=r['seed'],reason=r['failure']) for r in group if r['failure']],
                        recovery_rate=sum(r['recovered'] for r in group)/seeds,
                        falls=sum(r['observed_fall'] for r in group))
            for key in ('com_rmse_m','peak_error_m','peak_tilt_rad','max_slip_m',
                        'torque_rms_nm','settled_s','push_rmse_m_s2'):
                values = [r[key] for r in completed if r[key] is not None]
                item['mean_'+key] = float(np.mean(values)) if values else None
            summary.append(item)
    report = dict(seed_start=seed_start,seeds=seeds,summary=summary)
    write_json(output/'trials.json',dict(trials=rows))
    write_json(output/'summary.json',report)
    return report
