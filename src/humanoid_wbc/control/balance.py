"""Fixed double-support LIPM feedback in the initialized local world frame."""
import numpy as np
import osqp
from scipy import sparse

from .lipm import LIPM
from .lqr import discrete_lqr


class BalancePlanner:
    dt = .04
    horizon = 20
    tolerance = 1e-6
    # Inset rectangle inside the nominal G1 contact hull, in metres.
    lower = np.array([-.035, -.07])
    upper = np.array([.095, .07])

    def __init__(self, mode, com):
        if mode not in ('lqr', 'mpc'):
            raise ValueError('Expected lqr or mpc')
        self.mode = mode
        self.reference = np.array(com[:2], dtype=float)
        if not np.all((self.lower < self.reference) & (self.reference < self.upper)):
            raise ValueError('Equilibrium outside support')
        model = LIPM(height=com[2], dt=self.dt)
        self.omega2 = model.gravity / model.height
        a, b = model.discrete_matrices()
        self.A = np.kron(a, np.eye(2))
        self.B = np.kron(b, np.eye(2))
        q, r = np.diag([10., 10., 1., 1.]), np.eye(2)
        self.gain, terminal, _ = discrete_lqr(self.A, self.B, q, r)
        self.cop = self.reference.copy()
        self.last_time = None
        self.records = []
        if mode == 'mpc':
            self._setup(q, r, terminal)

    def _setup(self, q, r, terminal):
        # Variables: N predicted state errors followed by N CoP offsets.
        n = self.horizon
        lag = sparse.diags(np.ones(n-1), -1, shape=(n,n))
        difference = sparse.kron(sparse.eye(n)-lag, np.eye(2))
        self.slew_weight = .5
        costs = [q]*(n-1) + [terminal, sparse.kron(sparse.eye(n), r)
                                  + self.slew_weight * (difference.T @ difference)]
        dynamics = sparse.eye(4*n) - sparse.kron(lag, self.A)
        self.constraints = sparse.bmat([
            [dynamics, -sparse.kron(sparse.eye(n), self.B)],
            [None, sparse.eye(2*n)]], format='csc')
        self.lo = np.r_[np.zeros(4*n), np.tile(self.lower-self.reference, n)]
        self.hi = np.r_[np.zeros(4*n), np.tile(self.upper-self.reference, n)]
        self.linear = np.zeros(6*n)
        self.solver = osqp.OSQP()
        self.solver.setup(P=sparse.block_diag(costs, format='csc'), q=self.linear,
                          A=self.constraints, l=self.lo, u=self.hi, verbose=False,
                          eps_abs=self.tolerance, eps_rel=self.tolerance,
                          warm_starting=True, max_iter=2000)

    def _optimize(self, state):
        offset = 4*self.horizon
        self.lo[:4] = self.hi[:4] = self.A @ state
        self.linear[offset:offset+2] = -self.slew_weight*(self.cop-self.reference)
        self.solver.update(q=self.linear, l=self.lo, u=self.hi)
        result = self.solver.solve(raise_error=False)
        info = result.info
        record = dict(status=info.status, iterations=info.iter,
                      solve_us=info.solve_time*1e6, feasible=False)
        self.records.append(record)
        if info.status != 'solved' or result.x is None or not np.isfinite(result.x).all():
            return None
        values = self.constraints @ result.x
        if not np.all((values >= self.lo-5*self.tolerance) & (values <= self.hi+5*self.tolerance)):
            return None
        record['feasible'] = True
        return self.reference + result.x[offset:offset+2]

    def command(self, now, position, velocity):
        state = np.r_[position-self.reference, velocity]
        if not np.isfinite(now) or not np.isfinite(state).all():
            raise ValueError('Nonfinite balance input')
        if self.last_time is not None and now < self.last_time:
            raise ValueError('Balance clock moved backwards')
        if self.last_time is None or now-self.last_time >= self.dt-1e-10:
            requested = self._optimize(state) if self.mode == 'mpc' else None
            if requested is None:
                requested = self.reference - self.gain @ state
            if not np.isfinite(requested).all():
                raise RuntimeError('Invalid balance command')
            self.cop = np.clip(requested, self.lower, self.upper)
            self.last_time = now
        return self.cop.copy()

    def acceleration(self, now, position, velocity):
        return self.omega2*(position-self.command(now, position, velocity))
