import copy
import mujoco
import numpy as np
import pytest
from humanoid_wbc.estimation.sensors import SensorPacket,SyntheticSensors,load_sensor_model
from humanoid_wbc.estimation.contact import PressureContacts,EncoderKinematics
from humanoid_wbc.estimation.fusion import SensorFusion
from humanoid_wbc.simulation.estimated import estimator_config,oracle_snapshot
from humanoid_wbc.simulation.model import reset_data
from humanoid_wbc.estimation.so3 import exp,quaternion


def test_actual_accelerometer_gravity_and_axes():
    r=exp([.2,-.3,.1]);q=' '.join(map(str,quaternion(r)))
    model=mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><body quat="{q}"><site name="imu"/></body></worldbody><sensor><accelerometer name="a" site="imu"/><gyro name="w" site="imu"/></sensor></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    np.testing.assert_allclose(data.sensor('a').data,r.T@[0,0,9.81],atol=1e-12)
    np.testing.assert_allclose(data.sensor('w').data,0,atol=1e-12)
    model=load_sensor_model();data=reset_data(model)
    np.testing.assert_array_equal(model.site('estimator_imu').pos,[0,0,0])
    data.qvel[3:6]=[.1,.2,.3];mujoco.mj_forward(model,data)
    np.testing.assert_allclose(data.sensor('estimator_gyro').data,[.1,.2,.3],atol=1e-12)


def test_sensor_reproducibility_delay_dropout_and_readonly():
    model=load_sensor_model();data=reset_data(model);cfg=estimator_config()['sensors']
    a=SyntheticSensors(model,cfg,42);b=SyntheticSensors(model,cfg,42)
    saw=[]
    for tick in range(20):
        data.time=tick*.002
        pa,pb=a.sample(model,data),b.sample(model,data)
        assert len(pa)==len(pb)
        for x,y in zip(pa,pb):
            np.testing.assert_array_equal(x.values,y.values)
            assert x.timestamp<=x.delivery_time<=x.timestamp+cfg['max_delay_s']
            assert x.delivery_time<=data.time+1e-12
            assert not x.values.flags.writeable
            saw.append(x.kind)
    assert set(saw)=={'imu','encoders','pressure'}
    with pytest.raises(ValueError):a.sample(model,data)
    cfg=copy.deepcopy(cfg);cfg['dropout_probability']=1.
    lost=SyntheticSensors(model,cfg,42);data.time=0
    assert lost.sample(model,data)==[]
    assert all(v==1 for v in lost.dropped.values())


def test_pressure_hysteresis_and_encoder_only_fk():
    contact=PressureContacts(2,1)
    assert not contact.update(np.ones(8)*1.5).any()
    assert contact.update(np.ones(8)*2).all()
    assert contact.update(np.ones(8)*1.5).all()
    assert not contact.update(np.ones(8)*.5).any()
    k=EncoderKinematics();q=k.model.key_qpos[0,k.qids]
    p,v,j=k.evaluate(q,np.zeros(29))
    np.testing.assert_allclose(v,0)
    assert p.shape==(2,3) and j.shape==(2,3,29)


def initial_packets():
    model=load_sensor_model();data=reset_data(model)
    q=data.qpos[model.jnt_qposadr[model.actuator_trnid[:,0]]]
    return [SensorPacket('imu',0,0,0,[0,0,0,0,0,9.81]),SensorPacket('encoders',0,0,0,np.r_[q,np.zeros(29)]),SensorPacket('pressure',0,0,0,np.ones(8)*40)]


def test_ordering_duplicates_future_and_oracle_boundary():
    cfg=estimator_config();cfg['sensors']['max_delay_s']=0
    fusion=SensorFusion(cfg);packets=initial_packets()
    fusion.receive(list(reversed(packets)),0)
    assert fusion.filter is not None
    fusion.receive(packets,0)
    assert fusion.counters['duplicate']==3
    with pytest.raises(ValueError):fusion.receive([], -1)
    with pytest.raises(ValueError):fusion.receive([SensorPacket('imu',1,.01,.02,[0,0,0,0,0,9.81])],.01)
    m=load_sensor_model();d=reset_data(m)
    oracle=oracle_snapshot(m,d)
    with pytest.raises(TypeError):SensorFusion(cfg).receive([oracle],0)
    with pytest.raises(AttributeError):getattr(packets[0],'qpos')
    assert not oracle.position.flags.writeable
    with pytest.raises(RuntimeError,match='Stale IMU'):fusion.snapshot(.1)


def test_late_packets_not_retimestamped():
    cfg=estimator_config();cfg['sensors']['max_delay_s']=0
    fusion=SensorFusion(cfg);fusion.receive(initial_packets(),0)
    fusion.receive([SensorPacket('imu',2,.01,.01,[0,0,0,0,0,9.81])],.01)
    fusion.receive([SensorPacket('pressure',1,.005,.012,np.ones(8)*40)],.012)
    assert fusion.counters['late']==1
    assert fusion.contact_sample.timestamp==0
