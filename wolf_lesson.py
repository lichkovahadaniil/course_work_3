"""One false call per hunt, with an adaptive wolf and frozen hare policies."""
from pathlib import Path

import torch
from torch import nn

from hare_lesson import HORIZON, HarePolicy, Lesson, choose


def load_hare(seed, device):
    path = Path(__file__).parent / 'runs' / f'hare_calls_v3_{seed}' / 'hares.pt'
    state = torch.load(path, weights_only=True, map_location=device)
    hare = HarePolicy().to(device)
    hare.load_state_dict(state['policy'])
    return hare.eval().requires_grad_(False)


class WolfCaller(nn.Module):
    """One shared score function per action. No dictionary or symbol ID input."""
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, history):
        return self.score(history.float().log1p()).squeeze(-1)

    @staticmethod
    def remember(history, action, caught):
        # Columns are the number of unsuccessful and successful hunts.
        index = 2 * action + caught.long()
        history.flatten(1).scatter_add_(1, index[:, None], torch.ones_like(index[:, None]))


class Ambush(Lesson):
    def start(self):
        self._reset_state()
        self.direction = self._moves[1 + self.draw(4)]
        origin = 9 + torch.stack((self.draw(3), self.draw(3)), -1)
        distance = (6 if self.holdout else 4) + self.draw(2)
        self.initial_distance = distance
        self.positions[:, 0] = 0  # spare hare required by v2, silent and far away
        self.positions[:, 1] = origin
        self.positions[:, 2] = origin + distance[:, None] * self.direction
        self.food_cells[:, 0] = self._anchor_cells[-1]
        self.age[:, 1] = self.config.satiety

    def pursuit(self, obs):
        # Both species have the same speed. Pursue only a visible hare.
        cells = obs.predator.vision[:, 0, 2].flatten(1)
        offsets = self._vision_offsets[1].flatten(0, 1)
        delta = offsets[cells.argmax(1)]
        moving = cells.any(1) & (delta.abs().sum(1) > 1)
        # Hold the ambush when adjacent: simultaneous moves can swap cells.
        return (delta.float() @ self.axes.T).argmax(1) * moving

    @torch.no_grad()
    def hunt(self, hare, action):
        self.start()
        idle = torch.zeros_like(self._prev_move)
        msg = idle.clone()
        msg[:, 2] = action
        obs = self.step(idle, msg)[0]
        # Read through the actual sound channel, without sender identity.
        heard = obs.prey.messages[:, 1].sum(1)
        source = self.positions[:, 1] + (heard[:, -3:-1] * self.config.sound_radius).round().long()
        caught = torch.zeros_like(action, dtype=torch.bool)
        self.crossed = torch.zeros_like(caught)
        for t in range(HORIZON):
            x = self.features(obs.prey, heard[:, :-3], source)
            move = idle.clone()
            move[:, 1] = choose(hare(x), True)
            if t == 0:
                approach = (self._moves[move[:, 1]] * self.direction).sum(-1) > 0
            # Two stationary turns, then standard one-cell pursuit.
            if t >= 2:
                move[:, 2] = self.pursuit(obs)
            before = self.positions[:, 1:]
            after = before + self._moves[move[:, 1:]]
            self.crossed |= ~caught & (after == before.flip(1)).all(-1).all(-1)
            obs, _, _, info = self.step(move, idle)
            caught |= info.caught[:, 1]
        return caught, approach


