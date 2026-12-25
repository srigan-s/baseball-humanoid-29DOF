"""Normal feedback path: packets in, bounded joint commands out. No plant handle."""
import mujoco
import numpy as np
from ..simulation.variants import load_variant,arm_joints
from ..simulation.model import reset_data
from ..control.whole_body_qp import WholeBodyQP
from ..kinematics.ik import solve_position_ik
from .fusion import SensorFusion
from .so3 import quaternion


class SensorController:
    def __init__(self,config,mode='eskf',task='stand',trial=0,backend='python'):
        if task not in ('stand','reach'):raise ValueError('Expected stand or reach')
        self.model=load_variant('floating-torque')
        self.data=reset_data(self.model)
        self.fusion=SensorFusion(config,mode=mode,backend=backend)
        self.core=WholeBodyQP(self.model,self.data)
        self.task=task;self.trial=trial
        self.qids=self.model.jnt_qposadr[self.model.actuator_trnid[:,0]]
        self.vids=self.model.jnt_dofadr[self.model.actuator_trnid[:,0]]
        self.initial=self.data.qpos.copy()
        self.hand_start=self.data.site_xpos[self.model.site('left_hand').id].copy()
        offsets=([.025,.01,.015],[.015,-.01,.025],[-.015,.025,.01])
        if not 0<=trial<len(offsets):raise ValueError('Invalid reach trial')
        self.target=self.hand_start+offsets[trial]
        result=solve_position_ik(self.model,self.initial,'left_hand',self.target,arm_joints())
        if not result.success:raise ValueError('Configured target unreachable')
        self.goal=result.q
        self.arm_ids=[self.model.joint(name).qposadr[0] for name in arm_joints()]
        self.last_snapshot=None

    def receive(self,packets,now):
        self.fusion.receive(packets,now)

    def command(self,now):
        state,cov,q,v,contacts,omega=self.fusion.snapshot(now)
        if not contacts.all():raise RuntimeError('Measured double-support pressure unavailable')
        tilt=float(np.arccos(np.clip(state.r[2,2],-1,1)))
        if state.p[2]<.55 or tilt>.5:raise RuntimeError('Estimated fall threshold crossed')
        d=self.data;m=self.model
        d.qpos[:3]=state.p;d.qpos[3:7]=quaternion(state.r);d.qpos[self.qids]=q
        # MuJoCo free-joint translation velocity is world; angular velocity is body.
        d.qvel[:3]=state.v;d.qvel[3:6]=omega;d.qvel[self.vids]=v
        d.time=now
        mujoco.mj_forward(m,d)
        if self.task=='reach':
            s=np.clip((now-1)/2,0,1)
            blend=10*s**3-15*s**4+6*s**5
            rate=(30*s**2-60*s**3+30*s**4)/2
            acceleration=(60*s-180*s**2+120*s**3)/4
            delta=self.target-self.hand_start
            self.core.hand_reference=(self.hand_start+blend*delta,rate*delta,acceleration*delta)
            self.core.reference[self.arm_ids]=(1-blend)*self.initial[self.arm_ids]+blend*self.goal[self.arm_ids]
        self.last_snapshot=(state,cov)
        return self.core.solve(d)
