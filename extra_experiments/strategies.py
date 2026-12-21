"""Decision rules see only the local [fail, win] table. RNG has a separate stream."""
import math
import torch
from ecosystem import Ecosystem

BASELINES = ('Silent', 'Random', 'UCB1', 'Thompson', 'Oracle')


def tie_break(values, rng):
    uniform = torch.rand(values.shape, device=values.device, generator=rng)
    return uniform.masked_fill(values != values.amax(-1, keepdim=True), -1).argmax(-1)


def decide(name, history, rng, model=None, oracle=None):
    shape, k = history.shape[:-2], history.size(-2)
    device = history.device
    if name == 'Silent':
        return history[..., 0, 0]*0
    if name == 'Random':
        return torch.randint(1, k, shape, device=device, generator=rng)
    if name == 'Oracle':
        return torch.full(shape, oracle, dtype=torch.long, device=device)
    if name.startswith('Neural'):
        logits = model(history)
        u = torch.rand(logits.shape, generator=rng, device=device).clamp_min(1e-8)
        return (logits - (-u.log()).log()).argmax(-1)
    fail, win = history.float().unbind(-1)
    if name == 'UCB1':
        n = win + fail
        t = n.sum(-1, keepdim=True).clamp_min(1)
        safe = n.clamp_min(1)
        values = win/safe + math.sqrt(2)*(t.log()/safe).sqrt()
        return tie_break(values.masked_fill(n == 0, torch.inf), rng)
    if name == 'Thompson':
        # Independent gamma variates with unit scale give Beta(1+w,1+f).
        a = torch._standard_gamma(1+win, generator=rng)
        b = torch._standard_gamma(1+fail, generator=rng)
        return tie_break(a/(a+b), rng)
    raise ValueError(name)


class World(Ecosystem):
    def __init__(self, name, oracle=None, **kwargs):
        self.name, self.oracle = name, oracle
        super().__init__(**kwargs)

    def reset(self, seed):
        self.bandit_rng = torch.Generator(device=self.cfg.device).manual_seed(seed+12001)
        return super().reset(seed)

    def wolf_action(self):
        if self.name.startswith('Neural'):
            return super().wolf_action()
        # Reserve the exact same Gumbel draws as the original ecosystem.
        self.choose(torch.zeros_like(self.history[..., 0], dtype=torch.float))
        return decide(self.name, self.history, self.bandit_rng, oracle=self.oracle)

    def step(self):
        events, done, info = super().step()
        self.choice.masked_fill_(info.starved[:, self.cfg.n_prey:], 0)
        return events, done, info
