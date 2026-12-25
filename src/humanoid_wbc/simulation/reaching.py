"""Smooth one-hand task on the floating-base standing QP."""
import numpy as np
from .standing import StandingExperiment
from .variants import arm_joints
from ..kinematics.ik import solve_position_ik

class ReachingExperiment(StandingExperiment):
    OFFSETS=([.025,.01,.015],[.015,-.01,.025],[-.015,.025,.01])
    def __init__(self,trial=0,mode="integrated"):
        if not 0<=trial<len(self.OFFSETS):raise ValueError('trial must be 0, 1 or 2')
        if mode not in ("integrated","posture"):raise ValueError("Unknown reach controller")
        self.mode=mode
        self.trial=trial
        super().__init__()
    def reset(self):
        super().reset()
        self.hand_start=self.data.site_xpos[self.model.site('left_hand').id].copy()
        delta=np.array(self.OFFSETS[self.trial])
        if 1.875*np.linalg.norm(delta)/2. > .05 or (10/np.sqrt(3))*np.linalg.norm(delta)/4. > .1:
            raise ValueError('Trajectory exceeds 0.05 m/s or 0.1 m/s^2 reference limits')
        self.target=self.hand_start+delta
        result=solve_position_ik(self.model,self.data.qpos,'left_hand',self.target,arm_joints())
        if not result.success:raise ValueError('Target rejected by position IK')
        self.ik_posture=result.q
    def reference(self):
        duration=2.;s=np.clip((self.data.time-1.)/duration,0,1)
        blend=10*s**3-15*s**4+6*s**5
        velocity=(30*s**2-60*s**3+30*s**4)/duration
        acceleration=(60*s-180*s**2+120*s**3)/duration**2
        delta=self.target-self.hand_start
        return self.hand_start+blend*delta,velocity*delta,acceleration*delta
    def step(self):
        self.controller.hand_reference=self.reference() if self.mode=="integrated" else None
        # Compatible posture reference removes unnecessary conflict with hand task.
        s=np.clip((self.data.time-1.)/2.,0,1);blend=10*s**3-15*s**4+6*s**5
        ids=[self.model.joint(n).qposadr[0] for n in arm_joints()]
        self.controller.reference[ids]=(1-blend)*self.model.key_qpos[0,ids]+blend*self.ik_posture[ids]
        super().step()

class FixedReachingExperiment:
    """Matched fixed-base reference: same Cartesian offset and timing."""
    def __init__(self,trial=0):
        import mujoco
        from .variants import load_variant
        from .model import reset_data
        self.model=load_variant('fixed-position');self.data=reset_data(self.model)
        self.trial=trial;self.step_count=0
        self.hand_start=self.data.site_xpos[self.model.site('left_hand').id].copy()
        self.target=self.hand_start+np.array(ReachingExperiment.OFFSETS[trial])
        self.initial=self.data.qpos.copy()
        self.qids=self.model.jnt_qposadr[self.model.actuator_trnid[:,0]]
        result=solve_position_ik(self.model,self.data.qpos,'left_hand',self.target,arm_joints())
        if not result.success:raise ValueError('Fixed-base target rejected')
        self.goal=result.q
    reference=ReachingExperiment.reference
    def step(self):
        import mujoco
        if self.step_count%5==0:
            s=np.clip((self.data.time-1)/2,0,1);blend=10*s**3-15*s**4+6*s**5
            self.data.ctrl[:]=(self.initial+blend*(self.goal-self.initial))[self.qids]
        mujoco.mj_step(self.model,self.data);mujoco.mj_forward(self.model,self.data);self.step_count+=1
        if not np.isfinite(self.data.qpos).all() or any(w.number for w in self.data.warning):raise RuntimeError('Fixed-base simulation failure')
    def metrics(self):
        # Foot/CoM balance metrics are inapplicable to a welded-base comparison.
        return dict(foot_slip_m=0.,com_error_m=0.,tilt_rad=0.)
