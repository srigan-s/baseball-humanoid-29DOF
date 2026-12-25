"""Render the actual simulated reach, with synchronized evaluation-only traces."""
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle

from humanoid_wbc.control.motion import hand_pose
from humanoid_wbc.estimation.so3 import log, quaternion
from humanoid_wbc.simulation.motion_viewer import draw_motion
from humanoid_wbc.tasks.motion import MotionExperiment
from humanoid_wbc.telemetry.files import pyplot, write_json


OUTPUT = Path('artifacts/m14')
INK, MUTED, TEAL, AMBER = '#16253a','#526780','#007d75','#bd4e1c'


def capture():
    e = MotionExperiment('static',42)
    d, m, core = e.data,e.model,e.feedback.core
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0,0,.76]
    camera.distance, camera.azimuth, camera.elevation = 2.07,145,-10
    frames, trace = [], []
    initial = hand_pose(d,'left')
    with mujoco.Renderer(m,480,360) as renderer:
        for tick in range(2500):
            force = 5. if 750 <= tick < 800 else 0.
            d.body('torso_link').xfrc_applied[0] = force
            e.step()
            if tick < 5 or tick%5:
                continue
            state,cov = e.feedback.last_snapshot
            actual = hand_pose(d,'left')
            goal = e.targets['left'] if e.targets else initial
            point = e.planner.points.get('left')
            desired = point.pose if point else initial
            trace.append(dict(time_s=tick*.002,force_n=force,
                              goal_m=goal.position.tolist(),goal_wxyz=quaternion(goal.rotation).tolist(),
                              desired_m=desired.position.tolist(),desired_wxyz=quaternion(desired.rotation).tolist(),
                              actual_m=actual.position.tolist(),actual_wxyz=quaternion(actual.rotation).tolist(),
                              attitude_error_rad=float(np.linalg.norm(log(desired.rotation@actual.rotation.T))),
                              estimate_m=state.p.tolist(),truth_m=e.rows[-1][31:34],
                              sigma_m=np.sqrt(np.maximum(0,np.diag(cov)[:3])).tolist(),
                              com_m=d.body('pelvis').subtree_com[:2].tolist(),cop_m=core.balance.cop.tolist(),
                              torque_nm=float(np.max(abs(d.ctrl))),solve_ms=e.solver_timings[-1]*1000,
                              slip_m=float(np.linalg.norm(d.site_xpos[core.sites,:2]-
                                                         e.truth_initial_feet[:,:2],axis=1).max())))
            if tick%20 == 0 or tick == 2495:
                renderer.update_scene(d,camera)
                # Append the viewer's goal and CoP markers without clearing the robot.
                draw_motion(renderer.scene,e,append=True)
                frames.append((len(trace)-1,renderer.render().copy()))
    result = dict(status=e.planner.status.value,final_error_mm=float(1000*np.linalg.norm(
        d.site('left_hand').xpos-e.targets['left'].position)),max_slip_mm=max(r['slip_m'] for r in trace)*1000)
    write_json(OUTPUT/'replay.json',dict(seed=42,result=result,trace=trace))
    return trace,frames,core.balance,result


def render():
    trace,frames,balance,result = capture()
    plt = pyplot()
    fig = plt.figure(figsize=(14,8),dpi=100,facecolor='#f3f6fa')
    fig.text(.035,.935,'G1   /   Reach under disturbance',fontsize=24,weight='bold',color=INK)
    caption = fig.text(.035,.885,'',fontsize=14,color=TEAL,weight='bold')
    fig.text(.965,.94,'29 DOF    /    MUJOCO    /    SEED 42',ha='right',color=MUTED,fontsize=11)
    fig.text(.965,.89,'Replay at half speed   •   Truth for evaluation only',ha='right',color=MUTED)
    view = fig.add_axes([.035,.17,.30,.68])
    image = view.imshow(frames[0][1])
    view.axis('off')
    fig.text(.035,.12,'Fixed feet  /  No hardware or walking claim',color=INK,fontsize=11)
    fig.text(.035,.064,'Model: Unitree G1 via MuJoCo Menagerie   •   Controller: humanoid-wbc',color=MUTED)
    fig.text(.965,.064,'Contact and solver guards can abort stronger pushes.',ha='right',color=MUTED)
    def values(key):
        return np.array([row[key] for row in trace])
    times = values('time_s')
    axes = []
    for i,title in enumerate(('Hand X  /  mm','Base X  /  mm','Hand angle error  /  rad',
                              'Support plane  /  mm','Peak motor torque  /  Nm','Control solve  /  ms')):
        ax = fig.add_axes([.39+.32*(i%2),.66-.265*(i//2),.26,.17])
        ax.set_title(title,loc='left',fontsize=11,color=INK,weight='bold')
        ax.tick_params(colors=MUTED,labelsize=8)
        ax.grid(color='#e4ebf2')
        ax.spines[:].set_visible(False)
        if i != 3:
            ax.set_xlim(0,5)
            ax.axvspan(1.5,1.6,color=AMBER,alpha=.16)
            ax.set_xlabel('Simulation time (s)',fontsize=8,color=MUTED)
        axes.append(ax)
    for key,color,label in [('goal_m',MUTED,'Goal'),('desired_m',AMBER,'Plan'),('actual_m',TEAL,'Actual')]:
        axes[0].plot(times,values(key)[:,0]*1000,color=color,label=label,lw=1.5)
    x = values('estimate_m')[:,0]*1000
    band = values('sigma_m')[:,0]*3000
    axes[1].fill_between(times,x-band,x+band,color=TEAL,alpha=.14,label='3 sigma')
    axes[1].plot(times,x,color=TEAL,label='Estimate')
    axes[1].plot(times,values('truth_m')[:,0]*1000,color=AMBER,label='Truth')
    for i,key in [(2,'attitude_error_rad'),(4,'torque_nm'),(5,'solve_ms')]:
        axes[i].plot(times,values(key),color=TEAL,lw=1.3)
    lo,hi = balance.lower*1000,balance.upper*1000
    axes[3].add_patch(Rectangle(lo,*(hi-lo),facecolor='#d9efea',edgecolor=TEAL))
    axes[3].set(xlim=(-60,120),ylim=(-90,90),aspect='equal')
    com, = axes[3].plot([],[],'o',color=TEAL,label='CoM')
    cop, = axes[3].plot([],[],'x',color=AMBER,label='CoP')
    axes[3].legend(loc='center left',bbox_to_anchor=(1, .5),fontsize=8)
    for ax in axes[:2]:
        ax.legend(loc='upper left',fontsize=7,ncol=3)
    cursors = [ax.axvline(0,color=INK,lw=1) for i,ax in enumerate(axes) if i!=3]
    writer = FFMpegWriter(fps=12.5,codec='libx264',extra_args=['-pix_fmt','yuv420p','-crf','18'])
    with writer.saving(fig,str(OUTPUT/'reach.mp4'),100):
        for idx,pixels in frames:
            t = times[idx]
            image.set_data(pixels)
            for cursor in cursors:
                cursor.set_xdata([t,t])
            for marker,key in [(com,'com_m'),(cop,'cop_m')]:
                px,py = np.asarray(trace[idx][key])*1000
                marker.set_data([px],[py])
            phase = ('Stand on both feet' if t < .5 else 'Track the left-hand goal' if t < 1.5
                     else '5 N torso push for 100 ms' if t < 1.6 else 'Continue reaching after push'
                     if t < 3 else f"{result['status'].title()}   /   Final error {result['final_error_mm']:.2f} mm   /   Peak slip {result['max_slip_mm']:.2f} mm")
            caption.set_text(f'{t:.2f} s    {phase}')
            if t == 1.52:
                fig.savefig(OUTPUT/'dashboard.png')
            writer.grab_frame()
    plt.close(fig)
    print(result)


if __name__ == '__main__':
    render()
