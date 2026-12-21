"""Compare calls with paired counterfactuals after seven independent practice hunts."""
import argparse
import json
from pathlib import Path
import torch

from hare_lesson import choose
from wolf_lesson import Ambush, WolfCaller, load_hare


@torch.no_grad()
def evaluate(folder, batch=4096, seed=2843, device='cuda'):
    state = torch.load(folder / 'wolf.pt', weights_only=True, map_location=device)
    wolf = WolfCaller().to(device)
    wolf.load_state_dict(state['policy'])
    wolf.eval()
    report = dict(seed=seed, batch=batch, training_hares=state['hare_seeds'], results={})
    for s in (42, 37, 7, 11, 23, 53):
        hare = load_hare(s, device)
        # Only the evaluator inspects the sender; the wolf never sees these labels.
        food, warning = hare.sender(torch.eye(2, device=device)).argmax(-1).tolist()
        assert sorted((food, warning)) == [1, 2]
        result = report['results'][s] = dict(food=food, warning=warning, practice=[])
        torch.manual_seed(seed)
        history = torch.zeros(batch, 3, 2, device=device, dtype=torch.long)
        env = Ambush(batch, seed, device)
        for _ in range(7):
            action = choose(wolf(history), True)
            caught, _ = env.hunt(hare, action)
            wolf.remember(history, action, caught)
            result['practice'].append(dict(caught=caught.sum().item(),
                                           mimicked=(action == food).sum().item()))
        learned = choose(wolf(history), True)
        actions = dict(learned=learned, silent=torch.zeros_like(learned),
                       random_active=torch.randint_like(learned, 1, 3),
                       swapped=(3 - learned) % 3, cold=choose(wolf(history * 0), True))
        for far, label in enumerate(('standard', 'far')):
            rows = result[label] = {}
            for name, act in actions.items():
                # Reset layout RNG and movement noise for the same final encounter.
                torch.manual_seed(seed + 1 + far)
                trial = Ambush(batch, seed + 1 + far, device, bool(far))
                caught, approach = trial.hunt(hare, act)
                if name == 'learned':
                    reference = caught
                rows[name] = dict(sent=torch.bincount(act, minlength=3).tolist(),
                                  mimicked=(act == food).sum().item(),
                                  approached=approach.sum().item(), caught=caught.sum().item(),
                                  chain=((act == food) & approach & caught).sum().item(),
                                  learned_only=(reference & ~caught).sum().item(),
                                  control_only=(caught & ~reference).sum().item())
                if name == 'learned':
                    breakdown = rows[name]['distance'] = {}
                    for d in (6, 7) if far else (4, 5):
                        mask = trial.initial_distance == d
                        breakdown[d] = dict(n=mask.sum().item(), caught=(caught & mask).sum().item(),
                                            crossed=(trial.crossed & mask).sum().item())
            print(s, label, food, rows['learned']['mimicked'], rows['learned']['approached'],
                  *(v['caught'] for v in rows.values()), flush=True)
    (folder / f'evaluation_{seed}.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--seed', type=int, default=2843)
    p.add_argument('--device', default='cuda')
    evaluate(**vars(p.parse_args()))


