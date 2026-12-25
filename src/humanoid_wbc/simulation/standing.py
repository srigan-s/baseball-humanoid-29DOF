"""Unassisted floating-base standing, shared by headless and live runs."""
import mujoco
import numpy as np
import yaml
from .model import ROOT,reset_data,control_stride
from .variants import load_variant
from ..control.joint_pd import require_torque_motors
from ..control.whole_body_qp import WholeBodyQP

class StandingExperiment:
    def __init__(self, config=None, offset=0., *, model=None):
        self.cfg=yaml.safe_load((config or ROOT/'configs/standing.yaml').read_text())
        self.model=load_variant('floating-torque') if model is None else model
        require_torque_motors(self.model)
        self.data=reset_data(self.model)
        self.stride=control_stride(self.model.opt.timestep,self.cfg['control_dt_s'])
        self.offset=offset;self.target=None
        self.reset()

    def reset(self):
        m=self.model;d=self.data
        mujoco.mj_resetDataKeyframe(m,d,m.key('stand').id)
        mujoco.mj_forward(m,d)
        self.controller=WholeBodyQP(m,d)
        self.foot_initial=d.site_xpos[self.controller.sites].copy()
        d.qpos[m.joint('waist_pitch_joint').qposadr[0]]+=self.offset
        mujoco.mj_forward(m,d)
        self.step_count=0
        self.failure=None

    def metrics(self):
        m=self.model;d=self.data
        pelvis=m.body('pelvis').id
        tilt=float(np.arccos(np.clip(d.xmat[pelvis].reshape(3,3)[2,2],-1,1)))
        slip=float(np.max(np.linalg.norm(d.site_xpos[self.controller.sites,:2]-self.foot_initial[:,:2],axis=1)))
        loads=[0.,0.];counts=[0,0]
        floor=m.geom('floor').id
        for contact_id in range(d.ncon):
            contact=d.contact[contact_id]
            if floor not in (contact.geom1,contact.geom2):continue
            gid=contact.geom2 if contact.geom1==floor else contact.geom1
            name=m.geom(gid).name
            for side,prefix in enumerate(('left_contact_','right_contact_')):
                if name.startswith(prefix):
                    force=np.zeros(6);mujoco.mj_contactForce(m,d,contact_id,force)
                    loads[side]+=max(0.,float(force[0]));counts[side]+=1
        return dict(height_m=float(d.xpos[pelvis,2]),tilt_rad=tilt,foot_slip_m=slip,
                    com_error_m=float(np.linalg.norm(d.subtree_com[pelvis]-self.controller.com_reference)),
                    left_load_n=loads[0],right_load_n=loads[1],left_contacts=counts[0],right_contacts=counts[1])

    def check_support(self):
        metrics=self.metrics()
        if metrics['height_m']<self.cfg['fall_height_m'] or metrics['tilt_rad']>self.cfg['fall_tilt_rad']:
            raise RuntimeError('Fall threshold crossed')
        if min(metrics['left_contacts'],metrics['right_contacts'])<4:
            raise RuntimeError('Double-support corner contact assumption lost')

    def step(self):
        m=self.model;d=self.data
        try:
            self.check_support()
            if self.step_count%self.stride==0:d.ctrl[:]=self.controller.solve(d)
            mujoco.mj_step(m,d);mujoco.mj_forward(m,d)
            self.step_count+=1
            if not all(np.isfinite(x).all() for x in (d.qpos,d.qvel,d.qacc)) or any(w.number for w in d.warning):
                raise RuntimeError('Nonfinite state or simulator warning')
            if abs(d.time-self.step_count*m.opt.timestep)>1e-7:raise RuntimeError('Simulation time reset')
        except RuntimeError as error:
            d.ctrl[:]=0
            self.failure=str(error)
            raise
