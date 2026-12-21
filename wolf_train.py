"""Train a history-dependent bandit policy from real captures only."""
import argparse
import csv
from pathlib import Path
import torch

from policy_math import action_statistics
from hare_lesson import choose
from wolf_lesson import Ambush, WolfCaller, load_hare


def train(folder, seed=93, batch=1024, updates=48, device='cuda'):
    torch.manual_seed(seed)
    hares = [load_hare(s, device) for s in (42, 37)]
    folder.mkdir(parents=True, exist_ok=False)
    env = Ambush(batch, seed, device)
    wolf = WolfCaller().to(device)
    optimizer = torch.optim.Adam(wolf.parameters(), lr=.05)
    curve = [["cycle", "prey_model", *[f"hunt_{k+1}" for k in range(8)]]]
    for i in range(updates):
        history = torch.zeros(batch, 3, 2, device=device, dtype=torch.long)
        losses, rates = [], []
        for _ in range(8):
            scores = wolf(history)
            action = choose(scores.detach(), True)
            caught, _ = env.hunt(hares[i % 2], action)
            logp, entropy = action_statistics(scores, action)
            reward = caught.float()
            losses.append(-(logp * (reward - reward.mean()) + .005 * entropy).mean())
            rates.append(reward.mean().item())
            wolf.remember(history, action, caught)
        optimizer.zero_grad()
        torch.stack(losses).mean().backward()
        optimizer.step()
        curve.append([i+1, (42,37)[i % 2], *rates])
        if i % 8 == 0 or i + 1 == updates:
            print(i + 1, [round(r, 3) for r in rates], flush=True)
    torch.save(dict(policy=wolf.state_dict(), seed=seed, batch=batch, updates=updates,
                    hare_seeds=[42, 37]), folder / 'wolf.pt')

    with (folder/'learning.csv').open('w', newline='', encoding='utf8') as out:
        csv.writer(out).writerows(curve)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('--seed', type=int, default=93)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--updates', type=int, default=48)
    p.add_argument('--device', default='cuda')
    train(**vars(p.parse_args()))
