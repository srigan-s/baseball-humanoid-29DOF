"""Simulation-only sensor synthesis. No oracle fields appear in public packets."""
from dataclasses import dataclass
import heapq
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from ..simulation.variants import variant_xml


def readonly(values):
    result=np.array(values,dtype=float,copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class SensorPacket:
    kind: str
    sequence: int
    timestamp: float
    delivery_time: float
    values: np.ndarray

    def __post_init__(self):
        shapes={'imu':(6,), 'encoders':(58,), 'pressure':(8,)}
        if self.kind not in shapes or not isinstance(self.sequence,int) or self.sequence<0:
            raise ValueError('Invalid sensor kind or sequence')
        values=readonly(self.values)
        if values.shape!=shapes[self.kind] or not np.isfinite(values).all():
            raise ValueError('Invalid sensor payload')
        if not np.isfinite([self.timestamp,self.delivery_time]).all() or self.timestamp<0 or self.delivery_time<self.timestamp:
            raise ValueError('Invalid sensor timestamp')
        object.__setattr__(self,'values',values)


def load_sensor_model():
    tree=ET.fromstring(variant_xml('floating-torque'))
    add_estimator_imu(tree)
    return mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'))


def add_estimator_imu(tree):
    pelvis=tree.find(".//body[@name='pelvis']")
    ET.SubElement(pelvis,'site',name='estimator_imu',pos='0 0 0',quat='1 0 0 0',size='.005')
    sensor=tree.find('sensor')
    ET.SubElement(sensor,'gyro',name='estimator_gyro',site='estimator_imu',noise='0')
    ET.SubElement(sensor,'accelerometer',name='estimator_accel',site='estimator_imu',noise='0')


class SyntheticSensors:
    """Only the simulation harness owns this object, including true sensor biases."""
    def __init__(self, model, config, seed):
        self.config=dict(config)
        c=self.config
        for name in ('imu_period_ticks','encoder_period_ticks','contact_period_ticks'):
            if not isinstance(c[name],int) or c[name]<1:raise ValueError('Sampling periods must be positive integer ticks')
        for name,value in c.items():
            if name=='dropout_windows':continue
            if not np.isfinite(value) or value<0:raise ValueError(f'Invalid sensor parameter: {name}')
        if c['dropout_probability']>1:raise ValueError('Dropout probability exceeds one')
        for window in c['dropout_windows']:
            if window['kind'] not in ('imu','encoders','pressure') or not 0<=window['start']<window['end']:
                raise ValueError('Invalid dropout window')
        self.dt=float(model.opt.timestep)
        seeds=np.random.SeedSequence(seed).spawn(4)
        self.rng={kind:np.random.default_rng(s) for kind,s in zip(('imu','encoders','pressure','bias'),seeds)}
        self.bg=self.rng['bias'].normal(0,c['gyro_bias_std'],3)
        self.ba=self.rng['bias'].normal(0,c['accel_bias_std'],3)
        self.sequence={kind:0 for kind in ('imu','encoders','pressure')}
        self.queue=[];self.serial=0;self.last_tick=-1
        self.qids=model.jnt_qposadr[model.actuator_trnid[:,0]]
        self.vids=model.jnt_dofadr[model.actuator_trnid[:,0]]
        self.floor=model.geom('floor').id
        self.geoms={model.geom(f'{side}_contact_{i}').id:4*s+i for s,side in enumerate(('left','right')) for i in range(4)}
        self.dropped={kind:0 for kind in self.sequence}

    def sample(self, model, data):
        tick=round(float(data.time)/self.dt)
        if tick<=self.last_tick or abs(tick*self.dt-data.time)>1e-8:raise ValueError('Sensor clock must advance monotonically on physics ticks')
        self.last_tick=tick;c=self.config
        for kind,period in (('imu',c['imu_period_ticks']),('encoders',c['encoder_period_ticks']),('pressure',c['contact_period_ticks'])):
            if tick%period:continue
            rng=self.rng[kind];sequence=self.sequence[kind];self.sequence[kind]+=1
            if kind=='imu':
                interval=period*self.dt
                self.bg+=self.rng['bias'].normal(0,c['gyro_bias_rw']*np.sqrt(interval),3)
                self.ba+=self.rng['bias'].normal(0,c['accel_bias_rw']*np.sqrt(interval),3)
                values=np.r_[data.sensor('estimator_gyro').data+self.bg+rng.normal(0,c['gyro_std'],3),
                             data.sensor('estimator_accel').data+self.ba+rng.normal(0,c['accel_std'],3)]
            elif kind=='encoders':
                q=data.qpos[self.qids]+rng.normal(0,c['encoder_position_std'],29)
                quant=c['encoder_quantization_rad']
                if quant:q=np.round(q/quant)*quant
                values=np.r_[q,data.qvel[self.vids]+rng.normal(0,c['encoder_velocity_std'],29)]
            else:
                values=np.zeros(8)
                for cid in range(data.ncon):
                    contact=data.contact[cid]
                    if self.floor not in (contact.geom1,contact.geom2):continue
                    gid=contact.geom2 if contact.geom1==self.floor else contact.geom1
                    if gid in self.geoms:
                        force=np.zeros(6);mujoco.mj_contactForce(model,data,cid,force)
                        values[self.geoms[gid]]+=max(0.,force[0])
                values=np.maximum(0,values+rng.normal(0,c['pressure_std_n'],8))
            lost=rng.random()<c['dropout_probability'] or any(w['kind']==kind and w['start']<=data.time<w['end'] for w in c['dropout_windows'])
            if lost:
                self.dropped[kind]+=1
                continue
            delay=float(rng.uniform(0,c['max_delay_s']))
            packet=SensorPacket(kind,sequence,float(data.time),float(data.time)+delay,values)
            heapq.heappush(self.queue,(packet.delivery_time,self.serial,packet));self.serial+=1
        result=[]
        while self.queue and self.queue[0][0]<=data.time+1e-12:
            result.append(heapq.heappop(self.queue)[2])
        if len(self.queue)>1000:raise RuntimeError('Sensor queue capacity exceeded')
        return result
