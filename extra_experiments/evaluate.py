import json
import sys
import numpy as np
import torch
from hare_lesson import HarePolicy, choose
from wolf_lesson import Ambush, WolfCaller
from ecosystem import WOLF
from .training import codes, hare_path, load
from .base import P, R, C, run, Path
from .strategies import BASELINES, World, decide


@torch.no_grad()
def hunt(hare, k, name, path, oracle):
    batch, seed = 4096, P['ambush']
    model = load(path, WolfCaller()) if name.startswith('Neural') else None
    torch.manual_seed(seed)
    rng = torch.Generator(device='cuda').manual_seed(seed+12001)
    env = Ambush(batch, seed, 'cuda', symbols=k)
    history = torch.zeros(batch, k, 2, device='cuda', dtype=torch.long)
    trials = []
    for _ in range(30):
        # Keep movement noise identical, including the policy sampling slot.
        if model is not None:
            action = choose(model(history), True)
        else:
            choose(torch.zeros_like(history[..., 0], dtype=torch.float), True)
            action = decide(name, history, rng, oracle=oracle)
        caught, _ = env.hunt(hare, action)
        WolfCaller.remember(history, action, caught)
        trials.append(torch.stack((action, caught), 1))
    return torch.stack(trials).byte().cpu().numpy()


@torch.no_grad()
def grid(hare, name, path, oracle, batch, seed):
    world = World(name, oracle, batch=batch, seed=seed, hare=hare, device='cuda',
                  wolf_path=path or WOLF)
    counts = torch.zeros(batch, 3, device='cuda', dtype=torch.long)
    for _ in range(300):
        events, _, _ = world.step()
        counts += torch.stack([events[key].sum(1) for key in ('food','caught','hunger')], 1)
    return counts.short().cpu().numpy()


def evaluate(stage, v, s):
    first = stage == 1
    prefix = 's1' if first else f'v{v}'
    pair = [42,37] if first else json.loads((R/f'pair{v}.json').read_text())
    source = Path(f'runs/hare_calls_v3_{s}/hares.pt') if first else hare_path(v,s)
    hare = load(source, HarePolicy(v+1))
    food, alarm = codes(hare)
    attractive = 1 + hare.weights[3:].argmax().item()
    batch = 2048 if first else 1024
    settings = dict(V=v, hare=s, checkpoint=source, familiar=s in pair, food=food,
                    alarm=alarm, oracle=attractive, hunts=30, series=4096,
                    worlds=batch, steps=300, map_seed=P['map'], hunt_seed=P['ambush'],
                    rng_offset=12001)
    for name in [*BASELINES, *(f'Neural{i}' for i in P[f'wolves{stage}'])]:
        path = C/f'{prefix}_w{name[6:]}'/'wolf.pt' if name.startswith('Neural') else None
        oracle = attractive if name == 'Oracle' else None

        def job(folder):
            a = hunt(hare, v+1, name, path, oracle)
            m = grid(hare, name, path, oracle, batch, P['map'])
            np.savez_compressed(folder/'raw.npz', action=a[:,:,0], caught=a[:,:,1], grid=m)
            return [a[-1,:,1].mean().item(), m[:,1].mean().item()]

        run(f'{prefix}_{s}_{name}', dict(settings, strategy=name, wolf=path), job)


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        if arg == 's1':
            for s in P['original']:
                evaluate(1, 2, s)
        else:
            for s in P['hares2']:
                evaluate(2, int(arg), s)

