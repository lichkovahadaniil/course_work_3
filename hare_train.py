"""Clipped independent policy gradients with a shared reward and a short shaping warmup."""
import argparse
import csv
from pathlib import Path

import torch
from hare_lesson import HarePolicy, Lesson
from policy_math import action_statistics


def objective(scores, old, action, advantage, active):
    logp, entropy = action_statistics(scores, action)
    ratio = (logp - action_statistics(old, action)[0]).exp()
    gain = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
    return -((gain + .003 * entropy) * active).sum() / active.sum().clamp_min(1)


def train(folder, seed, updates, batch, device):
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    env = Lesson(batch, seed, device)
    policy = HarePolicy().to(device)
    optimizer = torch.optim.Adam([
        dict(params=policy.sender.parameters(), lr=.015),
        dict(params=[policy.weights, policy.rest], lr=.08)])
    curve = [["cycle", "food_rate", "escape_rate"]]
    for i in range(1, updates + 1):
        cue, sent, old, success, approach, x, action, scores, active = env.episode(policy)
        # Leave-one-out baseline within each context. No symbol labels.
        warmup = max(0., 1 - (i - 1) / 25)
        progress = torch.where(env.danger, -approach, approach).float()
        reward = warmup * progress + (1 - warmup) * success.float() - .005 * (sent != 0)
        groups = torch.stack((~env.danger, env.danger)).float()
        count = groups.sum(1)
        total = groups @ reward
        advantage = reward - (total[env.danger.long()] - reward) / (
            count[env.danger.long()] - 1).clamp_min(1)
        for _ in range(3):
            loss = objective(policy.sender(cue), old, sent, advantage, active[0])
            loss += objective(policy(x), scores, action, advantage, active)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        curve.append([i, *(groups @ success.float() / count).tolist()])
        if i % 25 == 0 or i == updates:
            print(i, (groups @ success.float() / count).tolist(),
                  policy.sender(torch.eye(2, device=device)).softmax(-1).detach().tolist(),
                  policy.weights.tolist(), flush=True)
            torch.save(dict(policy=policy.state_dict(), seed=seed, updates=i, batch=batch),
                       folder / 'hares.pt')

    with (folder/'learning.csv').open('w', newline='', encoding='utf8') as out:
        csv.writer(out).writerows(curve)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--updates', type=int, default=100)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--device', default='cuda')
    train(**vars(p.parse_args()))
