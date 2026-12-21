"""Log probability and entropy of discrete actions."""
from torch import Tensor


def action_statistics(logits: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
    log_probs = logits.log_softmax(dim=-1)
    chosen = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
    return chosen, entropy
