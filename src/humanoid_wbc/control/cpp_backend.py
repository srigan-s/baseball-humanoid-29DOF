"""Checked ctypes boundary to the optional C++17 core. No silent fallback."""
import ctypes
import os
from pathlib import Path
import sys
import numpy as np
from ..simulation.model import ROOT

class CppBackend:
    def __init__(self,library=None):
        suffix='.dylib' if sys.platform=='darwin' else '.so'
        path=Path(library or os.environ.get('HUMANOID_WBC_CPP_LIBRARY',ROOT/'build/cpp'/('libwbc_core'+suffix)))
        if not path.is_file():raise RuntimeError('C++ core missing. Run cmake -S . -B build -DCMAKE_BUILD_TYPE=Release and cmake --build build')
        self.library=ctypes.CDLL(str(path.resolve()))
        pointer=ctypes.POINTER(ctypes.c_double)
        self.library.wbc_abi_version.argtypes=[];self.library.wbc_abi_version.restype=ctypes.c_int
        if self.library.wbc_abi_version()!=1:raise RuntimeError('Unsupported C++ core ABI')
        self.library.wbc_cop.argtypes=[pointer,ctypes.c_double,pointer,pointer,pointer,ctypes.POINTER(ctypes.c_int)]
        self.library.wbc_lipm_step.argtypes=[ctypes.c_double]*3+[pointer,ctypes.c_double,pointer]
        self.library.wbc_planar_fk.argtypes=[pointer,pointer,ctypes.c_int,pointer]
        if hasattr(self.library,'wbc_com_task'):
            self.library.wbc_com_task.argtypes=[ctypes.c_double]+[pointer]*7
            self.library.wbc_com_task.restype=ctypes.c_int
        for name in ('wbc_cop','wbc_lipm_step','wbc_planar_fk'):getattr(self.library,name).restype=ctypes.c_int
    @staticmethod
    def array(value,shape):
        a=np.ascontiguousarray(value,dtype=np.float64)
        if a.shape!=shape or not np.isfinite(a).all():raise ValueError(f'Expected finite array with shape {shape}')
        return a
    @staticmethod
    def pointer(a):return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def com_task(self,omega2,position,cop,lower,upper,bias,disturbance):
        if not hasattr(self.library,'wbc_com_task'):
            raise RuntimeError('Rebuild the M12 native library: cmake --build build')
        fn=self.library.wbc_com_task
        arrays=[self.array(v,(2,)) for v in (position,cop,lower,upper,bias,disturbance)]
        out=np.empty(2)
        self.check(fn(omega2,*(self.pointer(v) for v in arrays),self.pointer(out)))
        return out
    @staticmethod
    def check(status):
        if status in (1,2):raise ValueError('Invalid input or infeasible equilibrium reference')
        if status:raise RuntimeError(f'C++ numerical kernel failed: status {status}')
    def cop_command(self,state,reference,gain,bounds):
        state=self.array(state,(2,));gain=self.array(gain,(1,2));bounds=self.array(bounds,(2,))
        command=ctypes.c_double();saturated=ctypes.c_int()
        self.check(self.library.wbc_cop(self.pointer(state),reference,self.pointer(gain),self.pointer(bounds),ctypes.byref(command),ctypes.byref(saturated)))
        return command.value,bool(saturated.value)
    def step(self,model,state,cop):
        state=self.array(state,(2,));out=np.empty(2)
        self.check(self.library.wbc_lipm_step(model.height,model.gravity,model.dt,self.pointer(state),cop,self.pointer(out)))
        return out
    def planar_fk(self,q,lengths=(.4,.3)):
        q=np.asarray(q,dtype=float)
        if q.ndim!=1 or not 1<=len(q)<=64:raise ValueError('Expected 1–64 angles')
        q=self.array(q,q.shape);lengths=self.array(lengths,q.shape);out=np.empty((4,4))
        self.check(self.library.wbc_planar_fk(self.pointer(q),self.pointer(lengths),len(q),self.pointer(out)))
        return out
