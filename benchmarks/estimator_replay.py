"""Same-trajectory, same-packet estimator ablation with a pressure outage.

Plant is oracle-controlled; neither filter influences it. This isolates drift
from closed-loop trajectory differences and explicitly permits outage propagation.
"""
from pathlib import Path
import copy
import json
import mujoco
import numpy as np
from humanoid_wbc.estimation.sensors import load_sensor_model,SyntheticSensors
from humanoid_wbc.estimation.fusion import SensorFusion
from humanoid_wbc.estimation.so3 import log
from humanoid_wbc.simulation.model import reset_data
from humanoid_wbc.simulation.estimated import estimator_config
from humanoid_wbc.control.whole_body_qp import WholeBodyQP
from humanoid_wbc.telemetry.files import write_csv,write_json,pyplot


def run(output=Path('artifacts/m8/replay'),seeds=5):
    cfg=estimator_config();cfg['sensors']['dropout_windows']=[dict(kind='pressure',start=3.,end=4.)]
    results=[]
    for seed in range(42,42+seeds):
        model=load_sensor_model();data=reset_data(model);controller=WholeBodyQP(model,data)
        sensors=SyntheticSensors(model,cfg['sensors'],seed)
        filters={mode:SensorFusion(cfg,mode=mode) for mode in ('imu','eskf')}
        traces={mode:[] for mode in filters}
        for tick in range(5000):
            packets=sensors.sample(model,data)
            for mode,fusion in filters.items():
                fusion.receive(packets,float(data.time))
                if fusion.filter is not None:
                    state,cov,*_=fusion.snapshot(float(data.time))
                    delta=state.p-data.qpos[:3];velocity=state.v-data.qvel[:3]
                    rotation=log(state.r.T@data.xmat[model.body('pelvis').id].reshape(3,3))
                    traces[mode].append([data.time,np.linalg.norm(delta),np.linalg.norm(velocity),np.linalg.norm(rotation),
                                         *delta,*np.sqrt(np.maximum(0,np.diag(cov)[:3])),fusion.filter.accepted,fusion.filter.rejected])
            if tick%5==0:data.ctrl[:]=controller.solve(data)
            mujoco.mj_step(model,data);mujoco.mj_forward(model,data)
        for mode,rows in traces.items():
            a=np.asarray(rows)
            write_csv(output/f'{seed}_{mode}.csv',['time_s','position_error_m','velocity_error_m_s','orientation_error_rad','error_x','error_y','error_z','sigma_x','sigma_y','sigma_z','accepted','rejected'],a)
            before=a[np.argmin(abs(a[:,0]-3.)),1];after=a[np.argmin(abs(a[:,0]-4.)),1]
            results.append(dict(seed=seed,estimator=mode,position_rmse_m=float(np.sqrt(np.mean(a[:,1]**2))),
                                velocity_rmse_m_s=float(np.sqrt(np.mean(a[:,2]**2))),orientation_rmse_rad=float(np.sqrt(np.mean(a[:,3]**2))),
                                pre_dropout_error_m=float(before),post_dropout_error_m=float(after),final_error_m=float(a[-1,1])))
        print(seed,results[-2:],flush=True)
    write_json(output/'summary.json',dict(config=cfg,trials=results,description='Same oracle trajectory and identical sensor packets, pressure withheld 3–4 s'))
    plt=pyplot();fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
    for mode in filters:
        a=np.genfromtxt(output/f'42_{mode}.csv',delimiter=',',names=True)
        axes[0].plot(a['time_s'],a['position_error_m'],label=mode)
    a=np.genfromtxt(output/'42_eskf.csv',delimiter=',',names=True)
    axes[1].plot(a['time_s'],a['error_x'],label='ESKF x error')
    axes[1].fill_between(a['time_s'],-3*a['sigma_x'],3*a['sigma_x'],alpha=.2,label='±3σ')
    for axis in axes:axis.axvspan(3,4,color='gray',alpha=.2,label='pressure dropout');axis.legend();axis.grid(alpha=.2)
    axes[0].set(ylabel='Position error norm (m)',title='Same-packet estimator ablation (seed 42)')
    axes[1].set(xlabel='Simulation time (s)',ylabel='Local x error (m)')
    fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    return results
if __name__=='__main__':run()
