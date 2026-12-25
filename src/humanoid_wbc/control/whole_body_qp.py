"""Double-support inverse-dynamics QP, world-frame contact forces."""
import mujoco
import numpy as np
import osqp
from scipy import sparse
from ..simulation.robot_interface import RobotInterface
from ..kinematics.jacobian import site_jacobian
from ..estimation.so3 import log

class WholeBodyQP:
    def __init__(self, model, data):
        self.model=model
        self.reference=data.qpos.copy()
        self.sites=[model.site(f'{side}_contact_{i}').id for side in ('left','right') for i in range(4)]
        self.feet = [model.body(f'{side}_ankle_roll_link').id for side in ('left', 'right')]
        self.B=RobotInterface(model).actuation_matrix()
        self.scratch=mujoco.MjData(model)
        self.com_reference=data.subtree_com[model.body('pelvis').id].copy()
        self.hand_reference=None
        self.hand_loads = {}
        self.posture_task = None
        self.balance=None
        self.motion=None
        self.motion_kp=400.
        self.observer=None
        self.native_task=None
        self.predicted_acceleration=None
        self.last=None
        self.status='not run'
        self.max_iterations=10000
        self.residual=np.inf

    def jacobians(self,data):
        m=self.model
        # Stabilize each rigid foot's twist. At nonzero angular velocity the
        # corners have different centripetal accelerations, not eight zero targets.
        j = np.zeros((12, m.nv))
        for i, body in enumerate(self.feet):
            mujoco.mj_jacBody(m, data, j[6*i:6*i+3], j[6*i+3:6*i+6], body)
        jc=np.zeros((3,m.nv))
        mujoco.mj_jacSubtreeCom(m,data,jc,m.body('pelvis').id)
        return j,jc

    def solve(self,data):
        m=self.model;n=m.nv;u=m.nu;nf=24;size=n+u+nf
        j,jcom=self.jacobians(data)
        eps=1e-6
        self.scratch.qpos[:]=data.qpos
        mujoco.mj_integratePos(m,self.scratch.qpos,data.qvel,eps)
        self.scratch.qvel[:]=data.qvel
        mujoco.mj_forward(m,self.scratch)
        jnext,comnext=self.jacobians(self.scratch)
        jdot=(jnext-j)@data.qvel/eps
        comdot=(comnext-jcom)@data.qvel/eps
        mass=np.zeros((n,n))
        mujoco.mj_fullM(m,data,mass)
        error=np.zeros(n)
        points = self.motion.update(data,self.reference) if self.motion is not None else {}
        mujoco.mj_differentiatePos(m,error,1.,data.qpos,self.reference)
        desired=80*error-18*data.qvel
        # Soft posture, base orientation and CoM objectives; hard dynamics.
        weights=np.ones(n);weights[:3]=0.;weights[3:6]=10.
        if self.posture_task is not None:
            self.posture_task(data, error, desired, weights)
        H=np.eye(size)*1e-6;linear=np.zeros(size)
        H[:n,:n]+=np.diag(weights)
        linear[:n]-=weights*desired
        com_acc=60*(self.com_reference-data.subtree_com[m.body('pelvis').id])-15*jcom@data.qvel-comdot
        if self.balance is not None:
            xy=data.subtree_com[m.body('pelvis').id,:2]
            velocity=jcom[:2]@data.qvel
            cop=self.balance.command(data.time,xy,velocity)
            disturbance = (self.observer.update(data.time,velocity,self.predicted_acceleration)
                           if self.observer is not None else np.zeros(2))
            if self.native_task is not None:
                com_acc[:2] = self.native_task.com_task(self.balance.omega2, xy, cop,
                                                         self.balance.lower, self.balance.upper,
                                                         comdot[:2], disturbance)
            else:
                com_acc[:2] = self.balance.omega2*(xy-cop)-comdot[:2]-disturbance
        H[:n,:n]+=100*jcom.T@jcom
        linear[:n]-=100*jcom.T@com_acc
        if self.hand_reference is not None:
            position, velocity, acceleration = self.hand_reference
            site=m.site('left_hand').id
            hand=np.zeros((3,n));next_hand=np.zeros((3,n))
            mujoco.mj_jacSite(m,data,hand,None,site)
            mujoco.mj_jacSite(m,self.scratch,next_hand,None,site)
            hand_bias=(next_hand-hand)@data.qvel/eps
            target_acc=acceleration+400*(position-data.site_xpos[site])+40*(velocity-hand@data.qvel)-hand_bias
            H[:n,:n]+=200*hand.T@hand
            linear[:n]-=200*hand.T@target_acc
        rhs=-data.qfrc_bias+data.qfrc_passive
        for side,point in points.items():
            frame='bat_target' if side == 'bat' else side+'_hand'
            site=data.site(frame)
            jac=site_jacobian(m,data,frame)
            if side in self.hand_loads:
                rhs += jac[:3].T@self.hand_loads[side]
            bias=(site_jacobian(m,self.scratch,frame)-jac)@data.qvel/eps
            pose_error=np.r_[point.pose.position-site.xpos,
                             log(point.pose.rotation@site.xmat.reshape(3,3).T)]
            target=(point.acceleration+self.motion_kp*pose_error
                    +2*np.sqrt(self.motion_kp)*(point.velocity-jac@data.qvel)-bias)
            weighted=jac.T*np.array([200.,200.,200.,8.,8.,8.])
            H[:n,:n]+=weighted@jac
            linear[:n]-=weighted@target
        H[n:n+u,n:n+u]+=np.eye(u)*1e-4
        H[n+u:,n+u:]+=np.eye(nf)*1e-5
        corners = np.zeros((nf, n))
        for i, site in enumerate(self.sites):
            mujoco.mj_jacSite(m, data, corners[3*i:3*i+3], None, site)
        dynamics=np.c_[mass,-self.B,-corners.T]
        contact=np.c_[j,np.zeros((len(j),u+nf))]
        # Velocity stabilization corrects numerical drift; no fixed-base support.
        contact_rhs=-jdot-20*j@data.qvel
        rows=[dynamics,contact];lower=[rhs,contact_rhs];upper=[rhs,contact_rhs]
        torque=np.zeros((u,size));torque[:,n:n+u]=np.eye(u)
        rows.append(torque);lower.append(m.actuator_ctrlrange[:,0]);upper.append(m.actuator_ctrlrange[:,1])
        friction=[];lo=[];hi=[]
        for i in range(8):
            row=np.zeros(size);row[n+u+3*i+2]=1
            friction.append(row);lo.append(0);hi.append(200)
            for axis in (0,1):
                for sign in (-1,1):
                    row=np.zeros(size);row[n+u+3*i+axis]=sign;row[n+u+3*i+2]=-.6/np.sqrt(2)
                    friction.append(row);lo.append(-np.inf);hi.append(0)
        rows.append(np.array(friction));lower.append(lo);upper.append(hi)
        A=np.vstack(rows);l=np.concatenate(lower);h=np.concatenate(upper)
        solver=osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(np.triu(H)),q=linear,A=sparse.csc_matrix(A),l=l,u=h,
                     verbose=False,eps_abs=1e-5,eps_rel=1e-5,max_iter=self.max_iterations,polishing=True)
        if self.last is not None:solver.warm_start(x=self.last)
        result=solver.solve(raise_error=False);self.status=result.info.status
        if self.status!='solved':raise RuntimeError('Standing QP: '+self.status)
        x=result.x;values=A@x
        self.residual=float(max(np.max(l-values),np.max(values-h),0))
        if not np.isfinite(x).all() or self.residual>0.005:raise RuntimeError('Standing QP residual rejected')
        self.last=x.copy()
        if self.observer is not None:
            self.predicted_acceleration = jcom[:2]@x[:n] + comdot[:2]
        return np.clip(x[n:n+u],m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
