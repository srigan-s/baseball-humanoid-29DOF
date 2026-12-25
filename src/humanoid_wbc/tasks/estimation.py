"""Measured M8 trials and oracle/IMU/contact-aided comparisons."""
from pathlib import Path
import copy
import hashlib
import json
import platform
import time
import mujoco
import numpy as np
from ..simulation.estimated import EstimatedExperiment,estimator_config
from ..telemetry.files import write_json,write_csv,pyplot

COLUMNS=(['time_s']+[f'{name}_{axis}' for name in ('position_error_m','velocity_error_m_s','attitude_error_rad') for axis in 'xyz']
         +[f'sigma_{name}_{axis}' for name in ('position_m','velocity_m_s','attitude_rad') for axis in 'xyz']
         +[f'{bias}_{axis}' for bias in ('gyro_bias_rad_s','accel_bias_m_s2') for axis in 'xyz']
         +['nis','accepted_contacts','rejected_contacts']
         +[f'{name}_{axis}' for name in ('estimated_position_m','true_position_m') for axis in 'xyz']
         +[f'{name}_{axis}' for name in ('estimated_quaternion','true_quaternion') for axis in 'wxyz']
         +['yaw_error_rad'])


def run_trial(output,*,mode='eskf',task='stand',seed=42,config=None,duration=None,push_n=0.,backend='python'):
    cfg=estimator_config(config) if not isinstance(config,dict) else copy.deepcopy(config)
    duration=duration if duration is not None else cfg['benchmark'][f'{task}_duration_s']
    if not np.isfinite(duration) or duration<=0:raise ValueError('Positive duration required')
    experiment=EstimatedExperiment(mode,task,seed,cfg,backend=backend)
    m=experiment.model;d=experiment.data
    failure=None;steps=round(duration/m.opt.timestep)
    rng=np.random.default_rng(seed);angle=rng.uniform(0,2*np.pi)
    force=push_n*np.array([np.cos(angle),np.sin(angle),0.])
    max_slip=0.;max_tilt=0.;max_joint_limit_violation=0.;max_residual=0.;true_fall=False
    try:
        for _ in range(steps):
            d.xfrc_applied[:]=0
            if 1<=d.time<1.1:d.xfrc_applied[m.body('torso_link').id,:3]=force
            experiment.step()
            # All following truth reads are evaluation only.
            sites=experiment.feedback.core.sites
            max_slip=max(max_slip,float(np.max(np.linalg.norm(d.site_xpos[sites,:2]-experiment.truth_initial_feet[:,:2],axis=1))))
            tilt=float(np.arccos(np.clip(d.xmat[m.body('pelvis').id].reshape(3,3)[2,2],-1,1)))
            max_tilt=max(max_tilt,tilt)
            if np.isfinite(experiment.feedback.core.residual):max_residual=max(max_residual,experiment.feedback.core.residual)
            q=d.qpos[experiment.feedback.qids];jids=m.actuator_trnid[:,0]
            max_joint_limit_violation=max(max_joint_limit_violation,float(np.max(m.jnt_range[jids,0]-q)),float(np.max(q-m.jnt_range[jids,1])))
            if d.qpos[2]<.55 or tilt>.5:
                true_fall=True;failure='Evaluation observed fall';break
    except (RuntimeError,ValueError) as error:failure=str(error)
    finally:d.xfrc_applied[:]=0
    array=np.asarray(experiment.rows)
    if len(array):write_csv(output/'trace.csv',COLUMNS,array)
    filt=experiment.feedback.fusion.filter
    result=dict(estimator=mode,backend=backend,task=task,seed=seed,duration_s=duration,simulated_seconds=float(d.time),
                completed=failure is None,observed_fall=true_fall,censored=bool(failure and not true_fall),failure=failure,
                position_rmse_m=float(np.sqrt(np.mean(np.sum(array[:,1:4]**2,axis=1)))) if len(array) else None,
                velocity_rmse_m_s=float(np.sqrt(np.mean(np.sum(array[:,4:7]**2,axis=1)))) if len(array) else None,
                orientation_rmse_rad=float(np.sqrt(np.mean(np.sum(array[:,7:10]**2,axis=1)))) if len(array) else None,
                final_position_error_m=float(np.linalg.norm(array[-1,1:4])) if len(array) else None,
                final_yaw_error_rad=float(array[-1,-1]) if len(array) else None,
                max_foot_slip_m=max_slip,max_tilt_rad=max_tilt,max_joint_limit_violation_rad=max_joint_limit_violation,
                max_qp_residual=max_residual,accepted_updates=filt.accepted if filt else 0,rejected_updates=filt.rejected if filt else 0,
                mean_nis=float(np.mean(filt.nis)) if filt and filt.nis else None,
                covariance_min_eigenvalue=float(np.linalg.eigvalsh(filt.P).min()) if filt else None,
                estimator_ms_p50_p95_p99=(1000*np.percentile(experiment.timings,[50,95,99])).tolist() if experiment.timings else [],
                controller_ms_p50_p95_p99=(1000*np.percentile(experiment.solver_timings,[50,95,99])).tolist() if experiment.solver_timings else [],
                packet_counters=experiment.feedback.fusion.counters,sensor_dropouts=experiment.sensors.dropped,
                push_force_world_n=force.tolist(),observer_failure=experiment.observer_failure,
                samples=len(array))
    if task=='reach':
        result['final_hand_error_m']=float(np.linalg.norm(d.site_xpos[m.site('left_hand').id]-experiment.target))
    result['passed']=bool(result['completed'] and result['position_rmse_m'] is not None
                          and result['position_rmse_m']<cfg['benchmark']['position_rmse_limit_m']
                          and result['orientation_rmse_rad']<cfg['benchmark']['orientation_rmse_limit_rad']
                          and max_slip<.02 and (task!='reach' or result['final_hand_error_m']<.01))
    write_json(output/'summary.json',result)
    if len(array):
        plt=pyplot();fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,layout='constrained')
        for row,(offset,sigma,label) in enumerate(((1,10,'Position x error (m)'),(4,13,'Velocity x error (m/s)'),(7,16,'Attitude x error (rad)'))):
            axes[row].plot(array[:,0],array[:,offset],label='error')
            axes[row].fill_between(array[:,0],-3*array[:,sigma],3*array[:,sigma],alpha=.2,label='±3σ marginal')
            axes[row].set(ylabel=label);axes[row].legend();axes[row].grid(alpha=.2)
        axes[-1].set_xlabel('Simulation time (s)');axes[0].set_title(f'{mode}: {task}; seed {seed}')
        fig.savefig(output/'uncertainty.png',dpi=140);plt.close(fig)
    return result


def benchmark(output,config=None,seeds=None,seed_start=42,backend='python'):
    cfg=estimator_config(config)
    count=cfg['benchmark']['seeds'] if seeds is None else seeds
    if not isinstance(count,int) or count<1:raise ValueError('seeds must be positive integer')
    scenarios=[('stand','stand',10.,0.,None),('reach','reach',6.,0.,None),('push_5n','stand',4.,5.,None),
               ('contact_dropout','stand',4.,0.,dict(kind='pressure',start=1.5,end=1.8)),
               ('imu_dropout','stand',3.,0.,dict(kind='imu',start=1.5,end=1.6))]
    results=[]
    for name,task,duration,push,window in scenarios:
        scenario_cfg=copy.deepcopy(cfg)
        if window:scenario_cfg['sensors']['dropout_windows']=[window]
        for seed in range(seed_start,seed_start+count):
            for mode in ('oracle','imu','eskf'):
                result=run_trial(output/name/f'{seed}_{mode}',mode=mode,task=task,seed=seed,config=scenario_cfg,duration=duration,push_n=push,backend=backend)
                result['scenario']=name;results.append(result)
        group=[r for r in results if r['scenario']==name]
        print(name,{mode:sum(r['completed'] for r in group if r['estimator']==mode) for mode in ('oracle','imu','eskf')},flush=True)
        write_json(output/'results.json',dict(config=cfg,trials=results,seed_start=seed_start,seeds=count,backend=backend,
                   platform=platform.platform(),mujoco=mujoco.__version__,config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()))
    summary=[]
    for name,*_ in scenarios:
        for mode in ('oracle','imu','eskf'):
            group=[r for r in results if r['scenario']==name and r['estimator']==mode]
            summary.append(dict(scenario=name,estimator=mode,trials=len(group),completed=sum(r['completed'] for r in group),
                                passed=sum(r['passed'] for r in group),censored=sum(r['censored'] for r in group),observed_falls=sum(r['observed_fall'] for r in group),
                                mean_position_rmse_m=float(np.mean([r['position_rmse_m'] for r in group if r['position_rmse_m'] is not None]))))
    write_json(output/'summary.json',dict(summary=summary,total_trials=len(results),seeds=count,seed_start=seed_start))
    return dict(summary=summary,total_trials=len(results),results_file=str(output/'results.json'))
