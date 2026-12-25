"""Paired, seeded tests. Controller aborts are censored, never successful recovery."""
from pathlib import Path
import time
import mujoco
import numpy as np
import yaml
from ..simulation.model import ROOT,reset_data
from ..simulation.variants import load_variant
from ..simulation.standing import StandingExperiment
from ..control.whole_body_qp import WholeBodyQP
from ..telemetry.files import write_json,write_csv,pyplot

class ObservedController:
    def __init__(self,mode,seed,noise):
        self.model=load_variant('floating-torque');self.observation=reset_data(self.model)
        self.core=WholeBodyQP(self.model,self.observation)
        self.sites=self.core.sites;self.com_reference=self.core.com_reference
        self.mode=mode;self.noise=noise;self.rng=np.random.default_rng(seed)
        self.residual=0.;self.timings=[];self.measured_rows=[]
    def solve(self,truth):
        m=self.model;d=self.observation
        d.qpos[:]=truth.qpos;d.qvel[:]=truth.qvel;d.time=truth.time
        if self.noise:
            mujoco.mj_integratePos(m,d.qpos,self.rng.normal(0,self.noise,m.nv),1.)
            d.qvel[:]+=self.rng.normal(0,self.noise,m.nv)
        mujoco.mj_forward(m,d)
        self.measured_rows.append([d.time,*d.qpos,*d.qvel])
        start=time.perf_counter()
        try:
            if self.mode=='wbc':
                torque=self.core.solve(d);self.residual=self.core.residual
            else:
                ids=m.jnt_qposadr[m.actuator_trnid[:,0]];vids=m.jnt_dofadr[m.actuator_trnid[:,0]]
                torque=np.clip(150*(self.core.reference[ids]-d.qpos[ids])-5*d.qvel[vids],m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
            return torque
        finally:self.timings.append(time.perf_counter()-start)

def trial(cfg,regime,seed,mode,output):
    rng=np.random.default_rng(seed);offset=float(rng.uniform(-.005,.005));angle=float(rng.uniform(0,2*np.pi))
    e=StandingExperiment(offset=offset);m=e.model;d=e.data
    e.controller=ObservedController(mode,seed+10000,regime['noise_std'])
    torso=m.body('torso_link').id
    m.body_mass[torso]*=regime['mass_scale'];m.body_inertia[torso]*=regime['mass_scale']
    initial_q=d.qpos.copy();initial_v=d.qvel.copy()
    mujoco.mj_setConst(m,d);d.qpos[:]=initial_q;d.qvel[:]=initial_v;mujoco.mj_forward(m,d)
    force=regime['force_n']*np.array([np.cos(angle),np.sin(angle),0.])
    rows=[];failure=None;recovery=None;inside_since=None;impulse=np.zeros(3);saturated=0;limit_violation=0.
    initial_hand=d.site_xpos[m.site('left_hand').id].copy()
    for _ in range(round(cfg['duration_s']/m.opt.timestep)):
        active=cfg['push_start_s']-1e-9<=d.time<cfg['push_start_s']+cfg['push_duration_s']-1e-9
        d.xfrc_applied[:]=0
        if active:d.xfrc_applied[torso,:3]=force
        try:e.step()
        except RuntimeError as error:failure=str(error);break
        if active:impulse+=force*m.opt.timestep
        saturated+=int(np.count_nonzero(np.isclose(d.ctrl,m.actuator_ctrlrange[:,0],atol=1e-5)|np.isclose(d.ctrl,m.actuator_ctrlrange[:,1],atol=1e-5)))
        limit_violation=max(limit_violation,float(np.max(d.ctrl-m.actuator_ctrlrange[:,1])),float(np.max(m.actuator_ctrlrange[:,0]-d.ctrl)))
        metrics=e.metrics();hand_error=float(np.linalg.norm(d.site_xpos[m.site('left_hand').id]-initial_hand))
        rows.append([d.time,*metrics.values(),np.linalg.norm(d.qvel[:3]),hand_error,e.controller.residual,*d.qpos,*d.qvel,*d.ctrl])
        end=cfg['push_start_s']+cfg['push_duration_s']
        inside=(d.time>=end and metrics['com_error_m']<=cfg['recovery_com_m'] and metrics['tilt_rad']<=cfg['recovery_tilt_rad'] and np.linalg.norm(d.qvel[:3])<=cfg['recovery_speed_m_s'])
        if not inside:inside_since=None
        elif inside_since is None:inside_since=d.time
        if inside_since is not None and d.time-inside_since>=cfg['recovery_dwell_s']-1e-9 and recovery is None:recovery=float(inside_since-end)
    d.xfrc_applied[:]=0
    a=np.asarray(rows);path=output/regime['name']/f'{seed:02d}_{mode}'
    if rows:write_csv(path.with_suffix('.csv'),['time_s',*metrics.keys(),'base_speed','hand_error','qp_residual']+[f'q{i}' for i in range(m.nq)]+[f'v{i}' for i in range(m.nv)]+[f'tau{i}' for i in range(m.nu)],a)
    if e.controller.measured_rows:write_csv(path.with_name(path.name+'_measurements.csv'),['time_s']+[f'q{i}' for i in range(m.nq)]+[f'v{i}' for i in range(m.nv)],e.controller.measured_rows)
    final=e.metrics();fell=final['height_m']<e.cfg['fall_height_m'] or final['tilt_rad']>e.cfg['fall_tilt_rad']
    return dict(regime=regime['name'],seed=seed,controller=mode,initial_waist_offset_rad=offset,
        force_world_n=force.tolist(),applied_impulse_ns=impulse.tolist(),mass_scale=regime['mass_scale'],noise_std=regime['noise_std'],
        saturated_actuator_samples=saturated,max_torque_limit_violation_nm=limit_violation,completed=failure is None,observed_fall=bool(fell),censored=bool(failure is not None and not fell),failure=failure,
        recovered=bool(failure is None and recovery is not None and inside_since is not None and d.time-inside_since>=cfg['recovery_dwell_s']-1e-9),recovery_time_s=recovery if failure is None else None,
        simulated_seconds=float(d.time),max_tilt_rad=float(a[:,2].max()) if rows else final['tilt_rad'],
        max_foot_slip_m=float(a[:,3].max()) if rows else final['foot_slip_m'],
        com_rmse_m=float(np.sqrt(np.mean(a[:,4]**2))) if rows else None,
        hand_rmse_m=float(np.sqrt(np.mean(a[:,10]**2))) if rows else None,
        max_qp_residual=float(a[:,11].max()) if rows else None,
        compute_ms_percentiles=(1000*np.percentile(e.controller.timings,[50,95,99])).tolist() if e.controller.timings else [])

def run(output:Path,config=None,seed_start=0):
    cfg=yaml.safe_load((config or ROOT/'configs/disturbances.yaml').read_text())
    if cfg['seeds']<1 or cfg['duration_s']<=cfg['push_start_s']+cfg['push_duration_s']+cfg['recovery_dwell_s']:raise ValueError('Invalid trial count or insufficient observation duration')
    results=[];summary=[]
    for regime in cfg['regimes']:
        for seed in range(seed_start,seed_start+cfg['seeds']):
            for mode in ('posture','wbc'):
                result=trial(cfg,regime,seed,mode,output);results.append(result)
        for mode in ('posture','wbc'):
            group=[r for r in results if r['regime']==regime['name'] and r['controller']==mode]
            summary.append(dict(regime=regime['name'],controller=mode,trials=len(group),completed=sum(r['completed'] for r in group),recovered=sum(r['recovered'] for r in group),observed_falls=sum(r['observed_fall'] for r in group),censored=sum(r['censored'] for r in group)))
        write_json(output/'results.json',dict(config=cfg,trials=results,summary=summary))
        print(regime['name'],summary[-2:],flush=True)
    plt=pyplot();fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for i,mode in enumerate(('posture','wbc')):
        group=[s for s in summary if s['controller']==mode]
        ax.bar(np.arange(len(group))+(i-.5)*.35,[s['recovered']/s['trials'] for s in group],width=.35,label=mode)
    ax.set_xticks(range(len(cfg['regimes'])),[r['name'] for r in cfg['regimes']],rotation=20)
    ax.set(ylabel='Fraction recovered and completed',ylim=(0,1.05),title='Paired trials; aborts count as unsuccessful');ax.legend()
    fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    return dict(summary=summary,trial_count=len(results),results_file=str(output/'results.json'))
