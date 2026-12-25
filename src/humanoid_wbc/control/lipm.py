"""Constant-height planar LIPM; x/y axes are independent copies."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import cont2discrete


@dataclass(frozen=True)
class LIPM:
    height: float = 0.75
    gravity: float = 9.81
    dt: float = 0.01

    def __post_init__(self):
        if not np.isfinite([self.height, self.gravity, self.dt]).all() or min(self.height, self.gravity, self.dt) <= 0:
            raise ValueError("Height, gravity and timestep must be finite and positive")

    def continuous_matrices(self):
        omega2 = self.gravity / self.height
        return np.array([[0., 1.], [omega2, 0.]]), np.array([[0.], [-omega2]])

    def discrete_matrices(self):
        a, b = self.continuous_matrices()
        ad, bd, _, _, _ = cont2discrete((a, b, np.eye(2), np.zeros((2, 1))), self.dt, method="zoh")
        return ad, bd


def cop_command(state, reference, gain, bounds) -> tuple[float, bool]:
    state, gain, bounds = (np.asarray(x, dtype=float) for x in (state, gain, bounds))
    if state.shape != (2,) or gain.shape != (1, 2) or bounds.shape != (2,):
        raise ValueError("Expected state (2,), feedback gain (1,2), bounds (2,)")
    if not all(np.isfinite(x).all() for x in (state, gain, bounds)) or not np.isfinite(reference):
        raise ValueError("Inputs must be finite")
    if bounds[0] >= bounds[1] or not bounds[0] <= reference <= bounds[1]:
        raise ValueError("Infeasible equilibrium reference or invalid support bounds")
    requested = float(reference - (gain @ (state - [reference, 0])).item())
    command = float(np.clip(requested, *bounds))
    return command, command != requested


def simulate_axis(model: LIPM, initial, gain, bounds, *, duration=5., reference=0.,
                  impulse_time=1., delta_velocity=0., controlled=True, backend="python") -> dict:
    """Exact ZOH updates, with a specified instantaneous velocity change.

    Impulse is applied before logging/control at its timestamp. This is the
    point-mass model's J/m velocity jump, not a MuJoCo torso contact simulation.
    """
    if backend not in ("python", "cpp"):
        raise ValueError("backend must be python or cpp")
    native = None
    if backend == "cpp":
        from .cpp_backend import CppBackend
        native = CppBackend()
    feedback = native.cop_command if native is not None else cop_command
    from ..simulation.model import control_stride
    steps = control_stride(model.dt, duration)
    if not np.isfinite([impulse_time, delta_velocity]).all() or not 0 <= impulse_time <= duration:
        raise ValueError("Impulse time must lie inside the experiment")
    impulse_step = 0 if impulse_time == 0 else control_stride(model.dt, impulse_time)
    state = np.asarray(initial, dtype=float).copy()
    cop_command(state, reference, gain, bounds)  # validate even for open loop
    a, b = model.discrete_matrices()
    times = np.arange(steps + 1) * model.dt
    states, commands, clipped = [], [], []
    for step in range(steps + 1):
        if step == impulse_step:
            state[1] += delta_velocity
        command, saturated = feedback(state, reference, gain, bounds) if controlled else (float(reference), False)
        states.append(state.copy())
        commands.append(command)
        clipped.append(saturated)
        if step < steps:
            state = native.step(model, state, command) if native is not None else a @ state + b[:, 0] * command
            if not np.isfinite(state).all():
                raise RuntimeError("LIPM diverged beyond finite numerical range")
    return {"time": times, "state": np.asarray(states), "cop": np.asarray(commands), "clipped": np.asarray(clipped)}


def recovery_time(times, states, event_time, position_tolerance, velocity_tolerance, dwell) -> float | None:
    """First post-event entry into both tolerances sustained for dwell seconds."""
    start = None
    for t, state in zip(times, states):
        inside = t >= event_time and abs(state[0]) <= position_tolerance and abs(state[1]) <= velocity_tolerance
        if not inside:
            start = None
        elif start is None:
            start = t
        if start is not None and t - start >= dwell - 1e-12:
            return float(start - event_time)
    return None
