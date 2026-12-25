"""Render logged configurations as a silent GIF; this is replay, not new physics."""
import argparse
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image
from .variants import load_variant

def render(csv_path,output,fixed=False):
    rows=np.atleast_1d(np.genfromtxt(csv_path,delimiter=',',names=True))
    model=load_variant('fixed-position' if fixed else 'floating-torque')
    data=mujoco.MjData(model);camera=mujoco.MjvCamera()
    camera.lookat[:]=[0,0,.8];camera.distance=2.;camera.azimuth=145;camera.elevation=-15
    frames=[]
    with mujoco.Renderer(model,height=480,width=640) as renderer:
        for row in rows[::25]:
            data.qpos[:]=[row[f'q{i}'] for i in range(model.nq)]
            mujoco.mj_forward(model,data);renderer.update_scene(data,camera)
            frames.append(Image.fromarray(renderer.render()).convert('P',palette=Image.Palette.ADAPTIVE))
    if not frames:raise ValueError('No replay samples')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    frames[0].save(output,save_all=True,append_images=frames[1:],duration=50,loop=0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--fixed',action='store_true')
    a=p.parse_args();render(a.csv,a.output,a.fixed)
if __name__=='__main__':main()
