"""Encoder-only FK and measured-pressure hysteresis. No plant data accepted."""
import mujoco
import numpy as np
from ..simulation.variants import load_variant


class EncoderKinematics:
    def __init__(self):
        self.model=load_variant('floating-torque')
        self.data=mujoco.MjData(self.model)
        self.qids=self.model.jnt_qposadr[self.model.actuator_trnid[:,0]]
        self.vids=self.model.jnt_dofadr[self.model.actuator_trnid[:,0]]
        self.sites=[self.model.site(f'{side}_foot').id for side in ('left','right')]

    def evaluate(self, q, velocity):
        q,velocity=np.asarray(q,float),np.asarray(velocity,float)
        if q.shape!=(29,) or velocity.shape!=(29,) or not np.isfinite(q).all() or not np.isfinite(velocity).all():raise ValueError('Expected measured hinge position/velocity vectors')
        d=self.data;m=self.model
        d.qpos[:]=0;d.qpos[3]=1;d.qpos[self.qids]=q
        d.qvel[:]=0;d.qvel[self.vids]=velocity
        mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
        positions=[];velocities=[];jacobians=[]
        for site in self.sites:
            j=np.zeros((3,m.nv));mujoco.mj_jacSite(m,d,j,None,site)
            positions.append(d.site_xpos[site].copy());jacobians.append(j[:,self.vids]);velocities.append(j[:,self.vids]@velocity)
        return np.array(positions),np.array(velocities),np.array(jacobians)


class PressureContacts:
    def __init__(self,on=2.,off=1.):
        if not 0<=off<on:raise ValueError('Contact hysteresis requires 0<=off<on')
        self.on,self.off=on,off
        self.active=np.zeros(8,dtype=bool)
    def update(self,forces):
        forces=np.asarray(forces,float)
        if forces.shape!=(8,) or not np.isfinite(forces).all() or np.any(forces<0):raise ValueError('Invalid measured pressure')
        self.active=np.where(self.active,forces>self.off,forces>=self.on)
        return self.active.reshape(2,4).all(axis=1)
