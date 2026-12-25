"""World-frame point-contact allocation. Forces N; moments Nm about CoM.

Eight foot-corner contacts provide moments through r cross f. The friction
square uses mu/sqrt(2), an inner approximation of the circular Coulomb cone.
Exact requested wrench is a hard equality; infeasible requests return no forces.
"""
from dataclasses import dataclass
import numpy as np
import osqp
from scipy import sparse

@dataclass(frozen=True)
class Allocation:
    status: str
    forces: np.ndarray | None
    residual: float | None

class ForceAllocator:
    def __init__(self, points, com, mu=0.6, max_normal=200.):
        points, com = np.asarray(points,float), np.asarray(com,float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points)==0 or com.shape != (3,):
            raise ValueError("Expected contact points (n,3) and CoM (3,)")
        if not all(np.isfinite(x).all() for x in (points,com)) or not np.isfinite([mu,max_normal]).all() or mu<=0 or max_normal<=0:
            raise ValueError("Finite geometry and positive friction/load bounds required")
        self.n=len(points); self.mu=mu; self.max_normal=max_normal
        self.wrench_map=np.zeros((6,3*self.n))
        constraints=[]; lower=[]; upper=[]
        for i,(x,y,z) in enumerate(points-com):
            self.wrench_map[:3,3*i:3*i+3]=np.eye(3)
            self.wrench_map[3:,3*i:3*i+3]=[[0,-z,y],[z,0,-x],[-y,x,0]]
            row=np.zeros(3*self.n);row[3*i+2]=1
            constraints.append(row);lower.append(0);upper.append(max_normal)
            for axis in (0,1):
                for sign in (-1,1):
                    row=np.zeros(3*self.n);row[3*i+axis]=sign;row[3*i+2]=-mu/np.sqrt(2)
                    constraints.append(row);lower.append(-np.inf);upper.append(0)
        self.lower=np.r_[np.zeros(6),lower];self.upper=np.r_[np.zeros(6),upper]
        self.solver=osqp.OSQP()
        self.solver.setup(P=sparse.eye(3*self.n,format="csc"),q=np.zeros(3*self.n),
            A=sparse.csc_matrix(np.vstack((self.wrench_map,constraints))),l=self.lower,u=self.upper,
            verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=10000,polishing=True,warm_starting=True)

    def solve(self, wrench):
        wrench=np.asarray(wrench,float)
        if wrench.shape!=(6,) or not np.isfinite(wrench).all():
            raise ValueError("Expected finite [Fx,Fy,Fz,Mx,My,Mz]")
        self.lower[:6]=wrench;self.upper[:6]=wrench
        self.solver.update(l=self.lower,u=self.upper)
        result=self.solver.solve(raise_error=False)
        if result.info.status != "solved":
            return Allocation(result.info.status,None,None)
        forces=result.x.reshape(self.n,3)
        residual=float(np.max(np.abs(self.wrench_map@result.x-wrench)))
        valid=(residual<1e-4 and np.min(forces[:,2])>=-1e-5
               and np.max(forces[:,2])<=self.max_normal+1e-5
               and np.all(np.abs(forces[:,:2])<=self.mu/np.sqrt(2)*forces[:,2,None]+1e-5))
        return Allocation("solved" if valid else "rejected numerical residual",forces.copy() if valid else None,residual)

def foot_corners():
    """Synthetic patches: 0.20 x 0.08 m, centres y=+/-0.10 m."""
    return np.array([[x,y+dy,0.] for y in (.10,-.10) for x in (-.10,.10) for dy in (-.04,.04)])
