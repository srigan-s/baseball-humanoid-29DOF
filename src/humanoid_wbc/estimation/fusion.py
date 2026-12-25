"""Chronological fixed-lag fusion and bounded prediction to controller time."""
import copy
import heapq
import numpy as np
from .sensors import SensorPacket
from .contact import EncoderKinematics,PressureContacts
from .eskf import ESKF


class SensorFusion:
    def __init__(self, config, initial_position=(0,0,.79), initial_rotation=None, mode='eskf', backend='python'):
        if mode not in ('eskf','imu'):raise ValueError('Expected eskf or imu')
        self.config=config;self.mode=mode;self.backend=backend
        self.initial_position=np.asarray(initial_position,float)
        self.initial_rotation=np.eye(3) if initial_rotation is None else np.asarray(initial_rotation,float)
        self.kinematics=EncoderKinematics()
        runtime=config['runtime']
        self.pressure=PressureContacts(runtime['pressure_on_n'],runtime['pressure_off_n'])
        self.filter=None;self.imu=None;self.encoders=None;self.contact_sample=None
        self.pending=[];self.serial=0;self.now=-1.
        self.last_sequence={k:-1 for k in ('imu','encoders','pressure')}
        self.last_timestamp={k:-1. for k in self.last_sequence}
        self.counters=dict(late=0,duplicate=0,stale_contact=0,accepted_packets=0)
        self.trusted=np.zeros(2,dtype=bool)
        self.last_slip=np.zeros(2)

    def receive(self, packets, now):
        if not np.isfinite(now) or now<self.now:raise ValueError('Fusion clock moved backwards')
        self.now=now
        order={'imu':0,'encoders':1,'pressure':2}
        for packet in packets:
            if not isinstance(packet,SensorPacket):raise TypeError('Normal feedback accepts SensorPacket only')
            if packet.delivery_time>now+1e-10:raise ValueError('Packet delivered before declared delivery time')
            heapq.heappush(self.pending,(packet.timestamp,order[packet.kind],self.serial,packet));self.serial+=1
        if len(self.pending)>1000:raise RuntimeError('Fusion queue capacity exceeded')
        watermark=now-self.config['sensors']['max_delay_s']
        while self.pending and self.pending[0][0]<=watermark+1e-10:
            packet=heapq.heappop(self.pending)[3]
            if packet.sequence<=self.last_sequence[packet.kind] or packet.timestamp<=self.last_timestamp[packet.kind]:
                self.counters['duplicate']+=1
                continue
            if self.filter is not None and packet.timestamp<self.filter.time-1e-10:
                self.counters['late']+=1
                continue
            self._advance(packet.timestamp)
            self.last_sequence[packet.kind]=packet.sequence
            self.last_timestamp[packet.kind]=packet.timestamp
            self.counters['accepted_packets']+=1
            if packet.kind=='imu':self.imu=packet
            elif packet.kind=='encoders':self.encoders=packet
            else:
                self.contact_sample=packet
                self.trusted=self.pressure.update(packet.values)
            if self.filter is None and self.imu is not None and self.encoders is not None:
                feet,_,_=self.kinematics.evaluate(self.encoders.values[:29],self.encoders.values[29:])
                cls=ESKF
                if self.backend=='cpp':
                    from .cpp_eskf import CppESKF
                    cls=CppESKF
                elif self.backend!='python':raise ValueError('Unknown estimator backend')
                self.filter=cls(self.initial_position,self.initial_rotation,feet,config=self.config['filter'])
                self.filter.time=packet.timestamp
                self.anchor_sequence=self.encoders.sequence
            if packet.kind=='pressure' and self.filter is not None and self.mode=='eskf':
                self._correct(packet.timestamp)
        self._advance(max(0.,watermark))

    def _advance(self,timestamp):
        if self.filter is None or self.imu is None:return
        dt=timestamp-self.filter.time
        if dt<=1e-10:return
        if timestamp-self.imu.timestamp>self.config['runtime']['max_imu_age_s']:
            raise RuntimeError('Stale IMU: prediction stopped')
        while dt>1e-10:
            step=min(dt,.01)
            fresh=self.contact_sample is not None and timestamp-self.contact_sample.timestamp<=self.config['runtime']['max_contact_age_s']
            self.filter.propagate(self.imu.values[:3],self.imu.values[3:],step,self.trusted & fresh)
            dt=timestamp-self.filter.time

    def joints(self,timestamp):
        if self.encoders is None:raise RuntimeError('Encoders unavailable')
        age=timestamp-self.encoders.timestamp
        if not -1e-10<=age<=self.config['runtime']['max_encoder_age_s']:
            raise RuntimeError('Stale or future encoders')
        return self.encoders.values[:29]+max(age,0)*self.encoders.values[29:],self.encoders.values[29:].copy()

    def _correct(self,timestamp):
        # The first encoder noise is already represented in the anchor prior.
        if self.encoders.sequence == self.anchor_sequence:
            return
        try:q,v=self.joints(timestamp)
        except RuntimeError:
            self.counters['stale_contact']+=1
            return
        feet,relative_velocity,j=self.kinematics.evaluate(q,v)
        s=self.filter.state;omega=self.imu.values[:3]-s.bg
        sigma=self.config['sensors']['encoder_position_std']
        quant=self.config['sensors']['encoder_quantization_rad']
        for side in range(2):
            speed=np.linalg.norm(s.v+s.r@(np.cross(omega,feet[side])+relative_velocity[side]))
            self.last_slip[side]=speed
            covariance=s.r@j[side]@j[side].T@s.r.T*(sigma*sigma+quant*quant/12)
            accepted=self.filter.correct_contact(feet[side],side,trusted=bool(self.trusted[side]),speed=speed,covariance=covariance)
            if not accepted:self.trusted[side]=False

    def snapshot(self,now):
        if self.filter is None or self.imu is None:raise RuntimeError('Estimator initializing')
        if now<self.filter.time-1e-10 or now-self.imu.timestamp>self.config['runtime']['max_imu_age_s']:
            raise RuntimeError('Stale IMU or future filter state')
        q,v=self.joints(now)
        predicted=copy.copy(self.filter)
        predicted.state=self.filter.state.copy();predicted.P=self.filter.P.copy()
        dt=now-predicted.time
        while dt>1e-10:
            fresh=self.contact_sample is not None and now-self.contact_sample.timestamp<=self.config['runtime']['max_contact_age_s']
            predicted.propagate(self.imu.values[:3],self.imu.values[3:],min(dt,.01),self.trusted & fresh)
            dt=now-predicted.time
        pressure_fresh=self.contact_sample is not None and now-self.contact_sample.timestamp<=self.config['runtime']['max_contact_age_s']
        contacts=self.pressure.active.reshape(2,4).all(axis=1) if pressure_fresh else np.zeros(2,bool)
        return predicted.state,predicted.P,q,v,contacts,self.imu.values[:3]-predicted.state.bg
