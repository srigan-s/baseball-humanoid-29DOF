"""Run with uv run --with torch==2.8.0 python benchmarks/train_residual.py."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from humanoid_wbc.control.disturbance import DisturbanceObserver
from humanoid_wbc.control.learned import CHECKPOINT, LearnedCorrection, ResidualFeatures
from humanoid_wbc.tasks.disturbance import PerturbedPlant
from humanoid_wbc.telemetry.files import write_json


class Teacher:
    def __init__(self):
        self.features = ResidualFeatures()
        self.observer = DisturbanceObserver()
        self.rows = []

    def update(self, now, velocity, prediction):
        x = self.features.update(now,velocity,prediction)
        y = self.observer.update(now,velocity,prediction)
        self.rows.append(np.r_[x,y])
        return np.zeros(2)  # Collect on nominal feedback only.


def episode(seed):
    plant = PerturbedPlant('gain' if seed%2 else 'friction',seed,False)
    rng = np.random.default_rng(seed+1000)
    for key in ('gyro_std','accel_std','encoder_velocity_std'):
        plant.sensors.config[key] *= rng.uniform(.75,1.25)
    teacher = Teacher()
    plant.feedback.core.observer = teacher
    angle = rng.uniform(0,2*np.pi)
    force = rng.uniform(2.,4.)*np.array([np.cos(angle),np.sin(angle)])
    for tick in range(1000):
        plant.data.body('torso_link').xfrc_applied[:2] = force if 400 <= tick < 500 else 0.
        plant.step()
    return np.asarray(teacher.rows)


def main():
    torch.manual_seed(13)
    torch.set_num_threads(1)
    started = perf_counter()
    episodes = np.stack([episode(seed) for seed in range(200,220)])
    output = Path('artifacts/m13')
    output.mkdir(parents=True,exist_ok=True)
    np.save(output/'episodes.npy',episodes)
    train, validation = (torch.tensor(a.reshape(-1,10),dtype=torch.float64)
                         for a in (episodes[:16],episodes[16:]))
    mean = train[:,:8].mean(0)
    scale = train[:,:8].std(0).clamp_min(1e-6)
    model = nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,2)).double()
    optimizer = torch.optim.Adam(model.parameters(),lr=.01)
    start = perf_counter()
    for _ in range(500):
        optimizer.zero_grad()
        loss = (model((train[:,:8]-mean)/scale)-train[:,8:]).square().mean()
        loss.backward()
        optimizer.step()
    seconds = perf_counter()-start
    with torch.no_grad():
        predicted = model((validation[:,:8]-mean)/scale)
        rmse = (predicted-validation[:,8:]).square().mean().sqrt().item()
    write_json(CHECKPOINT,dict(format='com-residual-v1',mean=mean.tolist(),scale=scale.tolist(),
               w1=model[0].weight.tolist(),b1=model[0].bias.tolist(),
               w2=model[2].weight.tolist(),b2=model[2].bias.tolist(),
               torch_version=str(torch.__version__),seed=13,epochs=500,train_seeds=[200,215],
               validation_seeds=[216,219],dataset_sha256=sha256(episodes.tobytes()).hexdigest()))
    frozen = LearnedCorrection()
    valid = ((validation[:,:8]-mean)/scale).abs().amax(1) <= 6
    expected = predicted[valid].numpy()
    expected /= np.maximum(1.,np.linalg.norm(expected,axis=1,keepdims=True)/.3)
    actual = np.stack([frozen.predict(x) for x in validation[valid,:8].numpy()])
    np.testing.assert_allclose(actual,expected,atol=1e-12)
    stats = dict(train_samples=len(train),validation_samples=len(validation),parity_samples=len(actual),
                 validation_component_rmse_m_s2=rmse,training_s=seconds,total_s=perf_counter()-started,
                 cpu_threads=1,parameters=sum(p.numel() for p in model.parameters()))
    write_json(output/'training.json',stats)
    print(stats)


if __name__ == '__main__':
    main()
