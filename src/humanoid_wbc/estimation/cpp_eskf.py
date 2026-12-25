"""C++ prediction/correction kernels with the same reference state contract."""
import ctypes
import numpy as np
from .eskf import ESKF,State
from ..control.cpp_backend import CppBackend


class CppESKF(ESKF):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.native=CppBackend().library
        ptr=ctypes.POINTER(ctypes.c_double);ints=ctypes.POINTER(ctypes.c_int)
        self.native.wbc_eskf_predict.argtypes=[ptr,ptr,ptr,ptr,ctypes.c_double,ptr,ints]
        self.native.wbc_eskf_predict.restype=ctypes.c_int
        self.native.wbc_eskf_contact.argtypes=[ptr,ptr,ptr,ctypes.c_int,ctypes.c_int,ctypes.c_double,ptr,ptr,ptr]
        self.native.wbc_eskf_contact.restype=ctypes.c_int
        names=('gyro_density','accel_density','gyro_bias_rw','accel_bias_rw','anchor_rw','rejected_anchor_rw','contact_std','nis_gate','slip_gate')
        self.parameters=np.array([self.config[k] for k in names],dtype=np.float64)

    @staticmethod
    def pointer(a):return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def pack(self):
        s=self.state
        return np.r_[s.p,s.v,s.r.ravel(),s.bg,s.ba,s.anchors.ravel()],np.ascontiguousarray(self.P.copy())

    def unpack(self,values,cov):
        self.state=State(values[:3].copy(),values[3:6].copy(),values[6:15].reshape(3,3).copy(),values[15:18].copy(),values[18:21].copy(),values[21:].reshape(2,3).copy())
        self.P=cov

    def propagate(self,gyro,accel,dt,trusted=(True,True)):
        gyro=np.ascontiguousarray(gyro,dtype=float);accel=np.ascontiguousarray(accel,dtype=float)
        trusted=np.ascontiguousarray(trusted,dtype=np.int32)
        if gyro.shape!=(3,) or accel.shape!=(3,) or trusted.shape!=(2,):raise ValueError('Bad IMU dimensions')
        values,cov=self.pack()
        status=self.native.wbc_eskf_predict(self.pointer(values),self.pointer(cov),self.pointer(gyro),self.pointer(accel),dt,self.pointer(self.parameters),trusted.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        if status:raise ValueError('C++ ESKF prediction rejected input/numerics')
        self.unpack(values,cov);self.time+=dt

    def correct_contact(self,relative,side,*,trusted=True,speed=0.,covariance=None):
        relative=np.ascontiguousarray(relative,dtype=float)
        noise=np.zeros((3,3)) if covariance is None else np.ascontiguousarray(covariance,dtype=float)
        if relative.shape!=(3,) or noise.shape!=(3,3) or not np.isfinite(noise).all() or not np.allclose(noise,noise.T) or np.linalg.eigvalsh(noise).min() < -1e-12:
            raise ValueError('Invalid contact covariance/input')
        values,cov=self.pack();nis=ctypes.c_double(-1)
        status=self.native.wbc_eskf_contact(self.pointer(values),self.pointer(cov),self.pointer(relative),side,int(trusted),speed,self.pointer(noise),self.pointer(self.parameters),ctypes.byref(nis))
        if status==1:raise ValueError('C++ ESKF correction rejected input/numerics')
        if nis.value>=0:self.nis.append(nis.value)
        if status==2:self.rejected+=1;return False
        if status!=0:raise RuntimeError('Unexpected native ESKF status')
        self.unpack(values,cov);self.accepted+=1;return True
