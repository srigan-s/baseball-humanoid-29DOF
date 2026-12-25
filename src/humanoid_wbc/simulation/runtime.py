"""Headless M12 adapter: M10 motion with native estimation and command supervision."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from time import perf_counter

import mujoco
import numpy as np

from ..tasks.motion import MotionExperiment


class RuntimeExperiment(MotionExperiment):
    def __init__(self, scenario='both', seed=42):
        self.handle = None
        self.worker = None
        self.epoch = 0
        super().__init__(scenario, seed, backend='cpp')

    def reset(self):
        self.close()
        super().reset()
        if not np.isclose(self.model.opt.timestep,.002) or self.model.nu != 29:
            raise ValueError('Runtime requires 29 motors at 500 Hz')
        self.epoch += 1
        self.pending = None
        self.snapshot = mujoco.MjData(self.feedback.model)
        backend = self.feedback.core.native_task
        self.lib = backend.library
        if not hasattr(self.lib,'wbc_gate_step'):
            raise RuntimeError('Rebuild the M12 native library: cmake --build build')
        ptr = ct.POINTER(ct.c_double)
        self.lib.wbc_gate_create.argtypes = [ptr,ptr]
        self.lib.wbc_gate_create.restype = ct.c_void_p
        self.lib.wbc_gate_destroy.argtypes = [ct.c_void_p]
        self.lib.wbc_gate_destroy.restype = None
        self.lib.wbc_gate_step.argtypes = [ct.c_void_p,ct.c_uint64,ct.c_uint64,ct.c_int,
                                           ptr,ct.c_int,ct.c_double,ptr]
        self.lib.wbc_gate_step.restype = ct.c_int
        self.bounds = [backend.array(v,(29,)) for v in self.model.actuator_ctrlrange.T]
        self.handle = self.lib.wbc_gate_create(*(backend.pointer(v) for v in self.bounds))
        if not self.handle:
            raise RuntimeError('Invalid motor gate bounds or allocation failure')
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.frames = []
        self.dispatch_times = []

    def close(self):
        if self.handle:
            self.data.ctrl[:] = 0
            self.lib.wbc_gate_destroy(self.handle)
            self.handle = None
        if self.worker:
            self.worker.shutdown(wait=True,cancel_futures=True)
            self.worker = None

    @staticmethod
    def _plan(planner, data, goal):
        start = perf_counter()
        if goal is None:
            planner.cancel(data)
        elif not planner.plan(data,goal):
            raise RuntimeError(planner.reason)
        return planner,goal,1000*(perf_counter()-start)

    def _submit(self, goal):
        if self.pending is not None:
            raise RuntimeError('Motion request queue full')
        data = self.feedback.data
        snapshot = self.snapshot
        snapshot.time = data.time
        snapshot.qpos[:] = data.qpos
        snapshot.qvel[:] = data.qvel
        mujoco.mj_forward(self.feedback.model,snapshot)
        # Existing curves are read-only. Give the worker private mutable buffers.
        planner = copy(self.planner)
        planner.paths = planner.paths.copy()
        planner.points = planner.points.copy()
        planner.scratch = mujoco.MjData(self.feedback.model)
        self.request = (self.epoch,self.step_count,self.planner,self.planner.paths,perf_counter())
        self.pending = self.worker.submit(self._plan,planner,snapshot,goal)

    def _consume(self):
        if self.pending is None:
            return
        epoch,tick,source,paths,sent = self.request
        if (epoch != self.epoch or source is not self.planner or paths is not source.paths or
                not 0 <= self.step_count-tick <= 50 or perf_counter()-sent > .05):
            raise RuntimeError('Expired or superseded motion plan')
        if self.pending.done() and self.step_count%5 == 0:
            planner,goal,ms = self.pending.result()
            self.pending = None
            planner.min_clearance = min(planner.min_clearance,self.planner.min_clearance)
            self.feedback.core.motion = self.planner = planner
            self.planning_ms.append(ms)
            if goal is not None:
                self.targets = goal.targets()

    def step(self):
        if not self.handle:
            raise RuntimeError('Runtime closed')
        self.tick_start = perf_counter()
        try:
            self._consume()
            super().step()
        except (ValueError,RuntimeError):
            self.close()
            raise

    def _advance_plant(self):
        # The first controller sample at tick 5 follows the sensor watermark.
        tick = self.step_count
        if tick < 5:
            self.data.ctrl[:] = 0
            return super()._advance_plant()
        fusion, core = self.feedback.fusion, self.feedback.core
        sensor_ns = round(min(fusion.last_timestamp.values())*1e9)
        if sensor_ns < 0:
            raise RuntimeError('Incomplete sensor snapshot')
        contact = bool(fusion.pressure.active.all())
        now_ns = round(self.data.time*1e9)
        if now_ns != tick*2_000_000:
            raise RuntimeError('Simulation clock discontinuity')
        fresh = tick%5 == 0
        stamp = (1,tick,now_ns)
        frame = [*stamp,sensor_ns,int(contact),int(fresh)]
        command = None
        if fresh:
            frame.extend((*stamp,int(core.status == 'solved'),*self.data.ctrl))
            command = core.native_task.pointer(self.data.ctrl)
        fault = self.lib.wbc_gate_step(self.handle,tick,sensor_ns,contact,command,
                                       core.status == 'solved',perf_counter()-self.tick_start,
                                       core.native_task.pointer(self.data.ctrl))
        self.dispatch_times.append(perf_counter()-self.tick_start)
        if fault:
            faults = ('ok','shutdown','clock','stale sensor','contact loss','state version',
                      'expired command','solver failure','invalid torque')
            reason = faults[fault] if 0 < fault < len(faults) else 'invalid gate'
            raise RuntimeError(f'Native motor gate stopped at tick {tick}: {reason}')
        self.frames.append(frame)
        super()._advance_plant()
