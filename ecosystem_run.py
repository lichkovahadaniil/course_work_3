"""Run the integrated map and optionally save per-tick observations of one world."""
import argparse
import json
from pathlib import Path

import torch
from ecosystem import Ecosystem


def snapshot(world):
    e = world.env
    return dict(positions=e.positions[0].tolist(),
                food=e._xy(e.food_cells[0][e.food_alive[0]]).tolist(),
                history=world.history[0].tolist())


def run(folder, **settings):
    world = Ecosystem(**settings)
    folder.mkdir(parents=True, exist_ok=False)
    c = world.cfg
    rows = []
    with (folder / 'world0.jsonl').open('w', encoding='utf8') as log:
        for tick in range(c.max_steps):
            before = snapshot(world)
            events, _, _ = world.step()
            rows.append({k: v.long().sum(1) for k, v in events.items()})
            frame = dict(tick=tick, **before, moves=world.moves[0].tolist(),
                         messages=world.messages[0].tolist(), incoming=world.incoming[0].tolist(),
                         events={k: v[0].nonzero().flatten().tolist()
                                 for k, v in events.items() if v[0].any()})
            log.write(json.dumps(frame) + '\n')
    totals = {k: torch.stack([r[k] for r in rows]).sum(0) for k in rows[0]}
    complete = (totals['ate_near_call'] > 0) & (totals['survived_warning'] > 0)
    complete &= totals['caught_after_lure'] > 0
    result = dict(settings=settings, food_code=world.food_code.item(),
                  all_three=complete.sum().item(),
                  totals={k: v.sum().item() for k, v in totals.items()},
                  per_world={k: v.tolist() for k, v in totals.items()})
    (folder / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(result['food_code'], result['all_three'], result['totals'])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--seed', type=int, default=91)
    p.add_argument('--hare-seed', type=int, default=42)
    p.add_argument('--device', default='cpu')
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--hares', type=int, default=6)
    p.add_argument('--wolves', type=int, default=1)
    p.add_argument('--patches', type=int, default=2)
    run(**vars(p.parse_args()))


