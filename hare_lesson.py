"""Two-hare signalling curriculum on the v2 grid. No predator learning."""
import torch
from torch import nn

from config import EnvConfig, MOVE_OFFSETS
from env import BatchedPredatorPreyEnv

HORIZON = 8


class HarePolicy(nn.Module):
    """Shared local policy. Rotation symmetry ties the four movement directions."""
    def __init__(self, symbols=3):
        super().__init__()
        self.sender = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, symbols))
        # Relative preference for each visual cue and each audible symbol.
        self.weights = nn.Parameter(torch.randn(2 + symbols) * .15)
        self.rest = nn.Parameter(torch.zeros(()))

    def forward(self, features):
        return (features @ self.weights +
                self.rest * (torch.arange(5, device=features.device) == 0))


class Lesson(BatchedPredatorPreyEnv):
    def __init__(self, batch, seed, device, holdout=False, symbols=3):
        super().__init__(EnvConfig(version=2, batch_size=batch, grid_size=21,
            n_prey=2, n_pred=1, n_food_patches=1, symbols=symbols, max_messages=2,
            prey_vision=2, sound_radius=8., device=device, seed=seed))
        self.holdout = holdout
        self.axes = self._moves.float()
        self.offsets = self._vision_offsets[0].float()

    def draw(self, n):
        return torch.randint(n, (self.config.batch_size,), generator=self.generator,
                             device=self.device)

    def start(self):
        self._reset_state()
        self.danger = self.draw(2).bool()
        self.direction = self._moves[1 + self.draw(4)]
        side = self.direction.flip(-1) * (2 * self.draw(2) - 1)[:, None]
        origin = 9 + torch.stack((self.draw(3), self.draw(3)), -1)
        distance = (6 if self.holdout else 4) + self.draw(2)
        target = origin + distance[:, None] * self.direction
        self.positions[:, 0] = target + side
        self.positions[:, 1] = origin
        self.positions[:, 2] = torch.where(self.danger[:, None], target, 0)
        patch = torch.stack((target, target - side, target + self.direction,
                             target + self.direction - side), 1)
        self.food_cells[:, 0] = torch.where(self.danger[:, None],
                                             self._anchor_cells[-1], self._ids(patch))
        self.age[:, 0] = 0
        self.age[:, 1] = self.config.satiety
        return self._observe(self.positions, self._prev_msg).prey

    def features(self, obs, packet, source):
        # Nearest visible food and predator. Remember a single call in world
        # coordinates, updating its bearing after each movement.
        vision = obs.vision[:, 1, 1::2].flatten(2)
        offsets = self.offsets.flatten(0, 1)
        nearest = (offsets.abs().sum(-1) + 20 * (1 - vision)).argmin(-1)
        visible = offsets[nearest].sign() * vision.amax(-1, keepdim=True)
        bearing = nn.functional.normalize((source - self.positions[:, 1]).float(), dim=-1)
        audio = packet[:, :, None] * bearing[:, None]
        return (torch.cat((visible, audio), 1) @ self.axes.T).transpose(1, 2)

    def chase(self):
        delta = self.positions[:, 1] - self.positions[:, 2]
        return ((delta.float() @ self.axes.T).argmax(1) * self.danger)

    @torch.no_grad()
    def episode(self, policy, mode='normal', random_actions=True):
        obs = self.start()
        cue = obs.vision[:, 0, 1::2].amax((-2, -1))
        logits = policy.sender(cue)
        sent = choose(logits, random_actions)
        delivered = sent
        k = self.config.symbols
        if mode == 'muted':
            delivered = torch.zeros_like(sent)
        elif mode == 'swapped':
            delivered = torch.where(sent > 0, sent % (k - 1) + 1, sent)
        elif mode == 'shuffled':
            delivered = sent.roll(1)
        elif mode != 'normal':
            raise ValueError(mode)
        idle = torch.zeros_like(self._prev_move)
        msg = idle.clone()
        msg[:, 0] = delivered
        obs = self.step(idle, msg)[0].prey
        packet = obs.messages[:, 1, 0, :k]
        source = self.positions[:, 1] + (obs.messages[:, 1, 0, k:k+2] *
                                          self.config.sound_radius).round().long()
        alive = torch.ones_like(self.danger)
        ate = ~alive
        steps = []
        for t in range(HORIZON):
            x = self.features(obs, packet, source)
            scores = policy(x)
            action = choose(scores, random_actions)
            active = alive & ~ate
            if t == 0:
                approach = (self._moves[action] * self.direction).sum(-1)
            steps.append((x, action, scores, active))
            move = idle.clone()
            move[:, 1] = action
            # Scripted pursuit with three extra wolf steps over eight turns.
            for sub in range(2 if t in (2, 5, 7) else 1):
                if sub:
                    move = idle.clone()
                move[:, 2] = self.chase()
                state, _, _, info = self.step(move, idle)
                obs = state.prey
                alive &= ~info.caught[:, 1]
                ate |= info.food_eaten[:, 1].bool() & alive
        success = torch.where(self.danger, alive, ate)
        return (cue, sent, logits, success, approach, *map(torch.stack, zip(*steps)))


def choose(scores, stochastic):
    if stochastic:
        u = torch.rand_like(scores).clamp_min(1e-8)
        return (scores - (-u.log()).log()).argmax(-1)
    return scores.argmax(-1)


