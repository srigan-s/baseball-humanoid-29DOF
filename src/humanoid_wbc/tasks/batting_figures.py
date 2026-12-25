"""Regenerate the RoboBatter article figures from physics and paired trials."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.font_manager import findfont, FontProperties
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont

from ..simulation.at_bat import FLIGHT, LAUNCH_HEIGHT, PITCH_DISTANCE, PLATE_HEIGHT
from ..simulation.batting import Pitched, PLATE
from ..telemetry.files import pyplot
from .curriculum import scenario


def replay(output):
    seed, pitch = scenario(3, 'validation', 33)
    scene = Pitched(pitch, seed, 'mpc')
    font = ImageFont.truetype(findfont(FontProperties(weight='bold')), 16)
    cameras = []
    for target, distance, azimuth in [((.65, 0., 1.4), 4., 90), ((.32, 0., 1.27), 1.35, 112)]:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = target
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, -6
        cameras.append(camera)

    frames, loads = [], []
    with mujoco.Renderer(scene.model, height=384, width=448) as renderer:
        while scene.step_count < 2900:
            scene.step()
            step = scene.step_count
            if step % 10 == 0:
                metrics = scene.metrics()
                loads.append((scene.data.time, metrics['left_load_n'], metrics['right_load_n']))
            slow = 900 <= step < 1050
            if step % (5 if slow else 50):
                continue
            frame = Image.new('RGB', (900, 430), '#101d31')
            for i, camera in enumerate(cameras):
                renderer.update_scene(scene.data, camera)
                frame.paste(Image.fromarray(renderer.render()), (452*i, 46))
            draw = ImageDraw.Draw(frame)
            draw.text((16, 13), 'ROBOBATTER   /   MPC     20033', '#80e4d5', font=font)
            draw.text((466, 13), scene.phase.replace('_', ' '), 'white', font=font)
            draw.text((882, 13), f'{scene.data.time:.3f} s', '#ffc672', font=font, anchor='ra')
            frames.append(frame.quantize(colors=128, dither=Image.Dither.NONE))
    if not scene.hit or not scene.plan:
        raise RuntimeError('Expected an active strike in the illustrated replay')
    frames[0].save(output/'stroke.gif', save_all=True, append_images=frames[1:],
                   duration=50, loop=0)

    plt = pyplot()
    fig, ax = plt.subplots(figsize=(9, 3.4), layout='constrained')
    t, left, right = np.array(loads).T
    for values, label, color in [(left, 'Left foot', '#00796b'), (right, 'Right foot', '#b64910')]:
        ax.plot(t, values, label=label, color=color, linewidth=2)
    for time, label in [(scene.plan.start, 'Windup'), (scene.hit['time_s'], 'Contact')]:
        ax.axvline(time, color='#52647d', linestyle=':')
        ax.text(time+.02, .93, label, transform=ax.get_xaxis_transform())
    ax.set(xlabel='Simulation time (s)', ylabel='Normal load (N)', xlim=(0, t[-1]), ylim=(0, 340))
    ax.legend(ncol=2, loc='upper right', frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output/'support.png', dpi=160)
    plt.close(fig)


def outcomes(trials, output):
    plt = pyplot()
    rows = json.loads(trials.read_text())['trials']
    labels = {'fixed': 'Fixed timing', 'predictive': 'Predictive', 'mpc': 'MPC', 'learned': 'MPC + PPO'}
    colors = {'Pass': '#00796b', 'No swing': '#79879d', 'Grasp lost': '#e79831', 'Other failure': '#b8394d'}
    seeds = sorted({r['seed'] for r in rows})
    fig, ax = plt.subplots(figsize=(10, 3), layout='constrained')
    for i, mode in enumerate(labels):
        bank = sorted((r for r in rows if r['mode'] == mode), key=lambda r: r['seed'])
        if [r['seed'] for r in bank] != seeds:
            raise ValueError(f'Expected one {mode} trial per pitch')
        for j, row in enumerate(bank):
            outcome = 'Pass' if row['passed'] else row['failure']
            ax.bar(j, .82, bottom=i-.41, width=.88, color=colors.get(outcome, colors['Other failure']))
    ax.set_yticks(range(len(labels)), labels.values())
    ax.set_xticks(range(len(seeds)), [str(s) for s in seeds], rotation=60)
    ax.invert_yaxis()
    ax.margins(x=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9)
    legend = [Patch(facecolor=color, label=label) for label, color in colors.items()]
    ax.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, 1), ncol=4, frameon=False)
    fig.savefig(output/'outcomes.png', dpi=160)
    plt.close(fig)


def setup(output):
    """Side views of the nominal incoming trajectories, before any collision."""
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout='constrained')
    profiles = [
        ('Full swing  /  20 g or 145 g', PITCH_DISTANCE, FLIGHT, LAUNCH_HEIGHT, PLATE_HEIGHT),
        ('PPO lob  /  145 g', 1.2, 1.2/1.25, PLATE[2], PLATE[2]),
    ]
    for ax, (title, length, flight, start, end) in zip(axes, profiles):
        t = np.linspace(0., flight, 101)
        z = start+(end-start)*t/flight+4.905*t*(flight-t)
        ax.plot(length*t/flight, z, color='#007f73', lw=3)
        ax.scatter([0, length], [start, end], c=['#102d46', '#b64910'], s=60, zorder=3)
        ax.text(0, start-.18, f'Release\n{start:.2f} m', va='top', color='#102d46')
        ax.text(length, end-.18, f'Crossing\n{end:.2f} m', va='top', ha='right', color='#b64910')
        ax.text(length/2, max(z)+.16, f'{length/flight:.2f} m/s   ·   {flight*1000:.0f} ms',
                ha='center', weight='bold', color='#007f73')
        ax.set(xlim=(-.05*length, 1.05*length), ylim=(0, 3.2), xticks=np.linspace(0, length, 5),
               xlabel='Horizontal travel (m)')
        ax.set_title(title, loc='left', weight='bold', color='#102d46')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    axes[0].set_ylabel('Height (m)')
    fig.savefig(output/'pitch-setup.png', dpi=170)
    plt.close(fig)


def aim_results(path, output):
    plt = pyplot()
    data = json.loads(path.read_text())['final']
    names = {'original': 'Original MPC', 'compact': 'Compact MPC', 'center': 'Fixed center',
             'nearest': 'Nearest forecast', 'edge': 'Uncertainty rule',
             'ppo_210': 'PPO 210', 'ppo_211': 'PPO 211', 'ppo_212': 'PPO 212'}
    n = data['center']['n']
    fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
    colors = {'Within 5 cm': '#00796b', 'Other controlled return': '#9ecfc6', 'Failed': '#e3a568'}
    for i, name in enumerate(names):
        row = data[name]
        if row['n'] != n:
            raise ValueError('Expected the same number of pitches for all selectors')
        centered, total = row['centered'], row['success']
        for left, right, color in zip([0, centered, total], [centered, total, n], colors.values()):
            ax.barh(i, right-left, left=left, color=color, height=.7)
        ax.text(centered/2, i, str(centered), ha='center', va='center', weight='bold', color='white')
        ax.text(n*1.02, i, f'{total}/{n}', va='center', weight='bold', color='#102d46')
    ax.set(yticks=range(len(names)), yticklabels=names.values(), xticks=[], xlim=(0, n*1.16))
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], ncol=3,
              loc='lower left', bbox_to_anchor=(0, 1), frameon=False)
    fig.savefig(output/'aim-results.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trials', type=Path)
    parser.add_argument('--aim-summary', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.aim_summary:
        setup(args.output)
        aim_results(args.aim_summary, args.output)
    else:
        replay(args.output)
    if args.trials:
        outcomes(args.trials, args.output)
