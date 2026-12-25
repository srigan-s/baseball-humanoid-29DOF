from pathlib import Path
import time
import numpy as np
from ..simulation.standing import StandingExperiment
from ..telemetry.files import write_json,write_csv,pyplot

def run(output:Path,config=None):
    base=StandingExperiment(config)
    cfg=base.cfg;trials=[];plt=pyplot();fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True,layout='constrained')
    for offset in cfg['initial_waist_offsets_rad']:
        experiment=StandingExperiment(config,offset);rows=[];timings=[];failure=None
        for step in range(round(cfg['duration_s']/experiment.model.opt.timestep)):
            start=time.perf_counter()
            try:experiment.step()
            except RuntimeError as error:failure=str(error);break
            if step%experiment.stride==0:timings.append(time.perf_counter()-start)
            metrics=experiment.metrics()
            rows.append([experiment.data.time,*metrics.values(),experiment.controller.residual,float(np.max(np.abs(experiment.data.ctrl)))])
        array=np.asarray(rows)
        passed=(failure is None and len(rows)>0 and max(r[3] for r in rows)<=cfg['max_foot_slip_m']
                and max(r[4] for r in rows)<=cfg['max_com_error_m'])
        result=dict(offset_rad=offset,passed=bool(passed),failure=failure,simulated_seconds=float(experiment.data.time),
                    max_foot_slip_m=float(array[:,3].max()) if len(rows) else None,
                    max_tilt_rad=float(array[:,2].max()) if len(rows) else None,
                    max_com_error_m=float(array[:,4].max()) if len(rows) else None,
                    max_constraint_residual=float(array[:,-2].max()) if len(rows) else None,
                    control_step_compute_ms_percentiles=np.percentile(timings,[50,95,99]).tolist() if timings else [])
        result['control_step_compute_ms_percentiles']=[1000*x for x in result['control_step_compute_ms_percentiles']]
        trials.append(result)
        if rows:
            write_csv(output/f'stand_{offset:+.3f}.csv',['time_s',*metrics.keys(),'constraint_residual','max_torque_nm'],array)
            axes[0].plot(array[:,0],array[:,1],label=f'waist offset {offset} rad')
            axes[1].plot(array[:,0],array[:,3]*1000,label=f'{offset} rad')
    output.mkdir(parents=True,exist_ok=True)
    axes[0].set(ylabel='Pelvis height (m)',title='Unassisted floating-base torque standing')
    axes[1].set(xlabel='Simulation time (s)',ylabel='Maximum foot slip (mm)')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.savefig(output/'standing.png',dpi=160);plt.close(fig)
    result=dict(passed=all(t['passed'] for t in trials),config=cfg,trials=trials)
    write_json(output/'summary.json',result)
    return result
