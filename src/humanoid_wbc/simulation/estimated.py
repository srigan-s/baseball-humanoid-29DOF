"""Simulation/evaluation harness. Only this layer owns oracle access."""
from dataclasses import dataclass
from pathlib import Path
import time
import mujoco
import numpy as np
import yaml
from .model import ROOT,reset_data
from ..estimation.sensors import load_sensor_model,SyntheticSensors,readonly
from ..estimation.controller import SensorController
from ..estimation.so3 import log


def estimator_config(path=None):
    return yaml.safe_load((Path(path) if path else ROOT/'configs/estimator.yaml').read_text())


@dataclass(frozen=True,slots=True)
class OracleSnapshot:
    timestamp: float
    position: np.ndarray
    velocity: np.ndarray
    rotation: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray


def oracle_snapshot(model,data):
    return OracleSnapshot(float(data.time),readonly(data.qpos[:3]),readonly(data.qvel[:3]),
                          readonly(data.xmat[model.body('pelvis').id].reshape(3,3)),readonly(data.qpos),readonly(data.qvel))


def yaw_error(estimate, truth):
    delta = np.arctan2(estimate[1,0], estimate[0,0]) - np.arctan2(truth[1,0], truth[0,0])
    return np.arctan2(np.sin(delta), np.cos(delta))


class EstimatedExperiment:
    def __init__(self,mode='eskf',task='stand',seed=42,config=None,trial=0,backend='python'):
        if mode not in ('oracle','imu','eskf'):raise ValueError('Unknown estimator')
        self.cfg=estimator_config() if config is None else config
        self.mode=mode;self.task=task;self.seed=seed;self.trial=trial;self.backend=backend
        self.model=load_sensor_model()
        self.data=reset_data(self.model)
        self.target=None
        self.reset()

    def reset(self):
        m=self.model;d=self.data
        mujoco.mj_resetDataKeyframe(m,d,m.key('stand').id);mujoco.mj_forward(m,d)
        self.sensors=SyntheticSensors(m,self.cfg['sensors'],self.seed)
        self.feedback=SensorController(self.cfg,'imu' if self.mode=='imu' else 'eskf',self.task,self.trial,self.backend)
        self.step_count=0;self.failure=None;self.rows=[];self.timings=[];self.solver_timings=[]
        self.target=self.feedback.target.copy() if self.task=='reach' else None
        self.last_received_time=-1.;self.observer_failure=None
        self.truth_initial_feet=d.site_xpos[self.feedback.core.sites].copy()

    def _oracle_command(self):
        # Explicit benchmark-only path. Never called by SensorController.
        d=self.data;c=self.feedback
        floor=self.model.geom('floor').id
        foot_ids={self.model.geom(f'{side}_contact_{i}').id for side in ('left','right') for i in range(4)}
        active=set()
        for contact in d.contact[:d.ncon]:
            if floor in (contact.geom1,contact.geom2):
                gid=contact.geom2 if contact.geom1==floor else contact.geom1
                if gid in foot_ids:active.add(gid)
        if len(active)<8:raise RuntimeError('Oracle double-support contact lost')
        if d.qpos[2]<.55:raise RuntimeError('Oracle fall threshold crossed')
        c.data.qpos[:]=d.qpos;c.data.qvel[:]=d.qvel;c.data.time=d.time
        mujoco.mj_forward(c.model,c.data)
        if self.task=='reach':
            s=np.clip((d.time-1)/2,0,1);blend=10*s**3-15*s**4+6*s**5
            delta=c.target-c.hand_start
            c.core.hand_reference=(c.hand_start+blend*delta,(30*s**2-60*s**3+30*s**4)/2*delta,(60*s-180*s**2+120*s**3)/4*delta)
            c.core.reference[c.arm_ids]=(1-blend)*c.initial[c.arm_ids]+blend*c.goal[c.arm_ids]
        return c.core.solve(c.data)

    def _advance_plant(self):
        mujoco.mj_step(self.model,self.data)

    def step(self):
        m=self.model;d=self.data
        try:
            packets=self.sensors.sample(m,d)
            start=time.perf_counter()
            if self.observer_failure is None:
                try:self.feedback.receive(packets,float(d.time))
                except RuntimeError as error:
                    if self.mode!='oracle':raise
                    self.observer_failure=str(error)
            self.timings.append(time.perf_counter()-start)
            if self.step_count%5==0:
                start=time.perf_counter()
                if self.mode=='oracle':d.ctrl[:]=self._oracle_command()
                elif self.feedback.fusion.filter is not None:d.ctrl[:]=self.feedback.command(float(d.time))
                elif d.time>.02:raise RuntimeError('Estimator initialization timed out')
                self.solver_timings.append(time.perf_counter()-start)
            # Truth is consumed here only for evaluation; no feedback branch uses it.
            if self.feedback.fusion.filter is not None and self.observer_failure is None:
                try:
                    state,cov,*_=self.feedback.fusion.snapshot(float(d.time))
                except RuntimeError as error:
                    if self.mode!='oracle':raise
                    self.observer_failure=str(error)
            if self.feedback.fusion.filter is not None and self.observer_failure is None:
                if self.mode=='oracle':
                    state.p=d.qpos[:3].copy();state.v=d.qvel[:3].copy()
                    state.r=d.xmat[m.body('pelvis').id].reshape(3,3).copy();cov=np.zeros_like(cov)
                truth=oracle_snapshot(m,d)
                position=state.p-truth.position;velocity=state.v-truth.velocity
                angle=log(state.r.T@truth.rotation)
                filt=self.feedback.fusion.filter
                self.rows.append([d.time,*position,*velocity,*angle,*np.sqrt(np.maximum(0,np.diag(cov)[:9])),
                                  *state.bg,*state.ba,filt.nis[-1] if filt.nis else 0.,filt.accepted,filt.rejected,
                                  *state.p,*truth.position,*state.q,*truth.qpos[3:7],yaw_error(state.r,truth.rotation)])
            self._advance_plant();mujoco.mj_forward(m,d);self.step_count+=1
            if not all(np.isfinite(x).all() for x in (d.qpos,d.qvel,d.qacc)) or any(w.number for w in d.warning):
                raise RuntimeError('Simulator numerical failure')
            if abs(d.time-self.step_count*m.opt.timestep)>1e-7:raise RuntimeError('Simulation clock reset')
        except (RuntimeError,ValueError) as error:
            d.ctrl[:]=0;self.failure=str(error)
            raise
