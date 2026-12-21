"""Train a history-dependent bandit policy from real captures only."""
import csv
import torch

from policy_math import action_statistics
from hare_lesson import choose
from wolf_lesson import Ambush, WolfCaller


def train(folder, seed, symbols, pair, hares, batch=1024, updates=48, device='cuda'):
    torch.manual_seed(seed)
    folder.mkdir(parents=True, exist_ok=False)
    env = Ambush(batch, seed, device, symbols=symbols)
    wolf = WolfCaller().to(device)
    optimizer = torch.optim.Adam(wolf.parameters(), lr=.05)
    curve = [["cycle", "prey_model", *[f"hunt_{k+1}" for k in range(24)]]]
    for i in range(updates):
        history = torch.zeros(batch, symbols, 2, device=device, dtype=torch.long)
        losses, rates = [], []
        for _ in range(24):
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
        curve.append([i+1, pair[i % 2], *rates])
        if i % 8 == 0 or i + 1 == updates:
            print(i + 1, [round(r, 3) for r in rates], flush=True)
    torch.save(dict(policy=wolf.state_dict(), seed=seed, batch=batch, updates=updates,
                    hare_seeds=pair), folder / 'wolf.pt')

    with (folder/'learning.csv').open('w', newline='', encoding='utf8') as out:
        csv.writer(out).writerows(curve)
