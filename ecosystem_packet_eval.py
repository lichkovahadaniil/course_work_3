"""First eligible message per world: paired replay for one listener."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from ecosystem import Ecosystem, WINDOW
from ecosystem_eval import paired


@torch.no_grad()
def simulate(settings, intervention, event):
    w = Ecosystem(**settings)
    e, n = w.env, w.cfg.n_prey
    rows = torch.arange(w.cfg.batch_size, device=e.device)
    tick = torch.full_like(rows, -1)
    target = torch.zeros_like(rows)
    approach = torch.zeros_like(rows)
    caught = torch.zeros_like(rows)
    alive = torch.ones_like(rows, dtype=torch.bool)
    eaten = torch.zeros_like(rows)
    initial = torch.zeros_like(e.positions)
    for t in range(w.cfg.max_steps):
        obs = w.obs.prey
        slot = obs.messages[..., 5].masked_fill(~obs.msg_mask, torch.inf).argmin(-1)
        idx = rows[:, None], torch.arange(n, device=e.device)[None], slot
        packet = obs.messages[idx]
        # Exactly one wolf. Select before movement, independently of the response.
        sender = e.message_senders[:, :n][idx]
        code = packet[..., :3].argmax(-1)
        kind = w.context.gather(1, sender.clamp_min(0))
        eligible = sender >= 0
        if event == "wolf":
            eligible &= (sender == n) & (code == w.food_code)
        elif event == "food":
            eligible &= (kind == 1) & (code == w.food_code) & (e.age >= w.cfg.satiety)
        elif event == "alarm":
            eligible &= (kind == 2) & (code == w.alarm_code)
        else:
            raise ValueError(event)
        eligible &= ~obs.vision[:, :, 1::2].any((-3,-2,-1))
        first = (tick < 0) & eligible.any(1) & (t <= w.cfg.max_steps-WINDOW)
        target = torch.where(first, eligible.long().argmax(1), target)
        tick = torch.where(first, t, tick)
        initial[first] = e.positions[first]
        selected = rows, target, slot[rows, target]
        if intervention == 'drop':
            obs.msg_mask[selected] &= ~first
        elif intervention == 'swap':
            values = obs.messages[selected]
            values[first] = values[first][:, [0,2,1,3,4,5]]
            obs.messages[selected] = values
        delta = packet[rows, target, 3:5] * (-1 if event == "alarm" else 1)
        _, _, info = w.step()
        toward = (e._moves[w.moves[rows, target]] * delta).sum(-1) > 0
        approach += (first & toward).long()
        active = (tick >= 0) & (t-tick < WINDOW) & alive
        caught += (active & info.caught[rows, target]).long()
        eaten |= (active & info.food_eaten[rows, target].bool()).long()
        alive &= ~(active & (info.rnn_reset[rows, target] | (info.starved[:, n] & (event == "wolf"))))
    return (torch.cat((tick[:, None], target[:, None], initial.flatten(1)), 1).cpu().numpy(),
            torch.stack((approach, caught, eaten), 1).cpu().numpy())


def run(folder, hare_seed, seed, event='wolf', batch=4096, steps=80, device='cuda'):
    settings = dict(hare_seed=hare_seed, seed=seed, batch=batch, steps=steps, device=device)
    folder.mkdir(parents=True, exist_ok=False)
    result = dict(settings=settings, event=event)
    for mode in ('normal', 'drop', 'swap'):
        ids, outcomes = simulate(settings, mode, event)
        if mode == 'normal':
            reference = ids
            valid = ids[:, 0] >= 0
            baseline = outcomes[valid]
            result['eligible'] = int(valid.sum())
            np.save(folder/'selection.npy', ids)
        assert np.array_equal(ids, reference)
        np.save(folder/(mode+'.npy'), outcomes)
        result[mode] = dict(rates=outcomes[valid].mean(0).tolist(),
            differences=[paired(x,y) for x,y in zip(baseline.T, outcomes[valid].T)])
        print(hare_seed, mode, result['eligible'], result[mode], flush=True)
    (folder/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--hare-seed',type=int,default=42)
    p.add_argument('--seed',type=int,default=8383)
    p.add_argument("--event",choices=("wolf","food","alarm"),default="wolf")
    run(**vars(p.parse_args()))

