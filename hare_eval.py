"""Paired interventions for the two-hare lesson."""
import argparse
import json
from pathlib import Path

import torch
from hare_lesson import HarePolicy, Lesson


@torch.no_grad()
def evaluate(folder, batch=8192, seed=1729, device='cuda'):
    checkpoint = torch.load(folder / 'hares.pt', map_location=device, weights_only=True)
    policy = HarePolicy().to(device)
    policy.load_state_dict(checkpoint['policy'])
    policy.eval()
    report = dict(training_seed=checkpoint['seed'], evaluation_seed=seed,
                  batch=batch, updates=checkpoint['updates'])
    for holdout, name in enumerate(('standard', 'far')):
        results = report[name] = {}
        for mode in ('normal', 'muted', 'swapped', 'shuffled'):
            torch.manual_seed(seed + holdout)
            env = Lesson(batch, seed + holdout, device, bool(holdout))
            cue, sent, _, success, approach, *_ = env.episode(policy, mode)
            if mode == 'normal':
                reference = (cue, sent, success)
            assert torch.equal(cue, reference[0]) and torch.equal(sent, reference[1])
            row = results[mode] = {}
            for key, mask, sign in [('food', ~env.danger, 1), ('escape', env.danger, -1)]:
                ok = success[mask]
                base = reference[2][mask]
                row[key] = dict(n=ok.numel(), successes=ok.sum().item(),
                    rate=ok.float().mean().item(),
                    first_step=(approach[mask] == sign).float().mean().item(),
                    sent=torch.bincount(sent[mask], minlength=3).tolist(),
                    normal_only=(base & ~ok).sum().item(),
                    intervention_only=(ok & ~base).sum().item())
            print(folder.name, name, mode, *(round(v['rate'], 4) for v in row.values()))
    (folder / 'evaluation.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folders', type=Path, nargs='+')
    p.add_argument('--batch', type=int, default=8192)
    p.add_argument('--seed', type=int, default=1729)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    for path in args.folders:
        evaluate(path, args.batch, args.seed, args.device)
