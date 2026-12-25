from pathlib import Path
import numpy as np
from ..simulation.reaching import ReachingExperiment,FixedReachingExperiment
from ..telemetry.files import write_json,write_csv,pyplot

def run(output:Path,config=None):
    if config is not None:raise ValueError('Reach uses preselected validated targets; custom config not supported')
    results=[];plt=pyplot();fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True,layout='constrained');ax=axes[0]
    for mode,trial in [(mode,trial) for mode in ("integrated","posture","fixed") for trial in range(3)]:
        e=FixedReachingExperiment(trial) if mode=="fixed" else ReachingExperiment(trial,mode)
        rows=[];failure=None
        for _ in range(3000):
            reference=e.reference()[0]
            try:e.step()
            except RuntimeError as error:failure=str(error);break
            hand=e.data.site_xpos[e.model.site('left_hand').id].copy();metrics=e.metrics()
            rows.append([e.data.time,*hand,*reference,*e.target,np.linalg.norm(hand-reference),metrics['foot_slip_m'],metrics['com_error_m'],metrics['tilt_rad'],*e.data.qpos])
        a=np.asarray(rows)
        final_error=float(np.linalg.norm(a[-1,1:4]-e.target)) if len(a) else None
        passed=failure is None and final_error is not None and final_error<.01 and a[:,11].max()<.02
        results.append(dict(controller=mode,trial=trial,passed=bool(passed),failure=failure,final_error_m=final_error,
                            hand_rmse_m=float(np.sqrt(np.mean(a[:,10]**2))) if len(a) else None,
                            max_foot_slip_m=float(a[:,11].max()) if len(a) else None))
        if len(a):
            write_csv(output/f'{mode}_reach_{trial}.csv',['time_s','hand_x','hand_y','hand_z','ref_x','ref_y','ref_z','target_x','target_y','target_z','error_m','foot_slip_m','com_error_m','tilt_rad']+[f'q{i}' for i in range(e.model.nq)],a)
            ax.plot(a[:,0],a[:,10]*1000,label=f'{mode} target {trial}')
            if mode=='integrated':axes[1].plot(a[:,0],a[:,12]*1000,label=f'CoM target {trial}')
    output.mkdir(parents=True,exist_ok=True);ax.set(xlabel='Simulation time (s)',ylabel='Hand trajectory error (mm)',title='Floating-base coordinated reaching');ax.legend()
    axes[1].set(xlabel='Simulation time (s)',ylabel='CoM error (mm)');axes[1].legend()
    fig.savefig(output/'reaching.png',dpi=160);plt.close(fig)
    result=dict(passed=all(r['passed'] for r in results if r['controller']=='integrated'),trials=results)
    write_json(output/'summary.json',result);return result
