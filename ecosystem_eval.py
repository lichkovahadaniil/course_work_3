"""Paired full-world comparisons. No changes to the production simulation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ecosystem import Ecosystem

MODES = ('normal','no_food','no_alarm','no_hares','swap_hares','no_wolf',
         'random_wolf','cold_wolf','mute')
KEYS = ('food','caught','hunger','hunts','wolf_calls','imitations','completed',
        'hunt_wins','caught_after_lure','ate_near_call','survived_warning')


class Control(Ecosystem):
    def __init__(self, mode, **settings):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        super().__init__(**settings)

    def reset(self, seed):
        self.extra = torch.Generator(device=self.cfg.device).manual_seed(seed + 12001)
        return super().reset(seed)

    def rabbits(self):
        move, msg, invite, threat, food, hungry = super().rabbits()
        # Preserve the sender's cooldown even if transmission is suppressed.
        if self.mode == 'no_food':
            msg = msg.masked_fill(invite, 0)
        elif self.mode == 'no_alarm':
            msg = msg.masked_fill(threat, 0)
        elif self.mode in ('no_hares','mute'):
            msg = torch.zeros_like(msg)
        elif self.mode == 'swap_hares':
            msg = (3-msg) % 3
        return move, msg, invite, threat, food, hungry

    def predators(self):
        if self.mode == 'cold_wolf':
            self.history.zero_()
        move, msg, start = super().predators()
        if self.mode in ('no_wolf','mute'):
            msg = torch.zeros_like(msg)
        elif self.mode == 'random_wolf':
            msg = torch.randint(1, 3, msg.shape, generator=self.extra, device=msg.device) * start
        self.choice = torch.where(start, msg, self.choice)
        return move, msg, start


def paired(x, y):
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError('Expected at least two paired worlds')
    mean = d.mean()
    margin = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return [float(mean), float(mean-margin), float(mean+margin)]


def run(folder, batch=2048, steps=300, seed=3571, device='cuda', hare_seed=42):
    settings = dict(batch=batch, steps=steps, seed=seed, device=device, hare_seed=hare_seed)
    folder.mkdir(parents=True, exist_ok=False)
    results = {}
    for mode in MODES:
        world = Control(mode, **settings)
        env = world.env
        initial = torch.cat([v.reshape(batch, -1) for v in
                             (env.positions, env.food_cells, env.age)], 1)
        if mode == 'normal':
            reference = initial
        assert torch.equal(reference, initial)
        counts = torch.zeros(batch, len(KEYS), device=device, dtype=torch.long)
        for _ in range(steps):
            events, _, _ = world.step()
            counts += torch.stack([events[k].sum(1) for k in KEYS], 1)
        results[mode] = counts.cpu().numpy()
        np.save(folder / (mode+'.npy'), results[mode])
        print(hare_seed, mode, results[mode].mean(0).round(3), flush=True)
    report = dict(settings=settings, keys=KEYS, means={}, differences={})
    for mode, values in results.items():
        data = dict(zip(KEYS, values.T))
        data['deaths'] = data['caught'] + data['hunger']
        report['means'][mode] = {k: float(x.mean()) for k,x in data.items()}
        if mode == 'normal':
            baseline = data
        else:
            report['differences'][mode] = {k: paired(baseline[k], x) for k,x in data.items()}
    (folder/'results.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('--seed', type=int, default=3571)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--device', default='cuda')
    p.add_argument('--hare-seed', type=int, default=42)
    run(**vars(p.parse_args()))
