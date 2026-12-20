"""Independent recurrent PPO for the two species."""

from dataclasses import fields

import torch
from torch import Tensor, nn

from config import PPOConfig
from env import SpeciesObservation
from models import ActorCritic


OBSERVATION_FIELDS = tuple(field.name for field in fields(SpeciesObservation))


def sample_action(logits: Tensor) -> tuple[Tensor, Tensor]:
    log_probs = logits.log_softmax(dim=-1)
    # Draw by inverse CDF across the action axis, with a guaranteed final bin.
    cdf = log_probs.exp().cumsum(dim=-1)
    uniform = torch.rand_like(cdf[..., :1])
    action = (cdf[..., :-1] <= uniform).sum(dim=-1)
    return action, log_probs.gather(-1, action[..., None]).squeeze(-1)


def action_statistics(logits: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
    log_probs = logits.log_softmax(dim=-1)
    chosen = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
    return chosen, entropy


def generalized_advantage(
    rewards: Tensor, values: Tensor, terminals: Tensor, last_value: Tensor,
    gamma: float, gae_lambda: float,
) -> Tensor:
    """Compute GAE for (T, B, N) trajectories with per-agent boundaries."""
    next_values = torch.cat((values[1:], last_value.unsqueeze(0)), dim=0)
    continuation = (~terminals).to(values.dtype)
    delta = rewards + gamma * continuation * next_values - values
    decay = gamma * gae_lambda * continuation
    advantage = torch.empty_like(values)
    running = torch.zeros_like(last_value)
    for tick in range(rewards.size(0) - 1, -1, -1):
        running = delta[tick] + decay[tick] * running
        advantage[tick] = running
    return advantage


class RolloutBuffer:
    def __init__(
        self, observation: SpeciesObservation, hidden: Tensor, config: PPOConfig,
    ) -> None:
        steps = config.rollout_steps
        shape = (steps, *hidden.shape[:-1])
        self.length = config.sequence_length
        self.obs = {}
        for name in OBSERVATION_FIELDS:
            value = getattr(observation, name)
            self.obs[name] = value.new_empty((steps, *value.shape))
        self.data = {
            name: hidden.new_empty(shape, dtype=dtype)
            for name, dtype in (
                ("reset", torch.bool), ("move", torch.long), ("msg", torch.long),
                ("log_prob", torch.float32), ("value", torch.float32),
                ("reward", torch.float32), ("terminal", torch.bool),
            )
        }
        self.initial_hidden = hidden.new_empty(
            (steps // self.length, *hidden.shape), dtype=torch.float32
        )

    def write(
        self, tick: int, observation: SpeciesObservation, hidden: Tensor, reset: Tensor,
        move: Tensor, msg: Tensor, log_prob: Tensor, value: Tensor, reward: Tensor,
        terminal: Tensor,
    ) -> None:
        for name, buffer in self.obs.items():
            buffer[tick].copy_(getattr(observation, name))
        for buffer, source in zip(
            self.data.values(), (reset, move, msg, log_prob, value, reward, terminal),
        ):
            buffer[tick].copy_(source)
        if tick % self.length == 0:
            self.initial_hidden[tick // self.length].copy_(hidden)

    def sequences(self, last_value: Tensor, config: PPOConfig) -> dict[str, Tensor]:
        data = self.data.copy()
        advantage = generalized_advantage(
            data.pop("reward"), data["value"], data.pop("terminal"), last_value,
            config.gamma, config.gae_lambda,
        )
        data["target"] = advantage + data.pop("value")
        data["advantage"] = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        data.update(self.obs)

        # Store every agent's chronological chunks as (chunk, time, feature...).
        hidden = self.initial_hidden.flatten(0, 2)
        length = config.sequence_length
        sequences = {}
        for name, tensor in data.items():
            tail = tensor.shape[3:]
            grouped = tensor.reshape(-1, length, *tensor.shape[1:])
            sequences[name] = grouped.transpose(1, 2).transpose(2, 3).reshape(-1, length, *tail)
        sequences["initial_hidden"] = hidden
        return sequences


class IPPO:
    def __init__(self, model: ActorCritic, config: PPOConfig, amp: bool = False) -> None:
        self.model = model
        self.config = config
        self.amp = amp
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    def autocast(self):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp)

    def update(self, buffer: RolloutBuffer, last_value: Tensor) -> dict[str, float]:
        cfg = self.config
        data = buffer.sequences(last_value, cfg)
        num_sequences = data["initial_hidden"].size(0)
        if cfg.minibatches > num_sequences:
            raise ValueError("Minibatches cannot exceed the number of trajectory sequences")
        device = last_value.device
        totals = torch.zeros(7, device=device)
        samples = 0
        for _ in range(cfg.ppo_epochs):
            order = torch.randperm(num_sequences, device=device)
            for indices in order.tensor_split(cfg.minibatches):
                batch = {
                    name: tensor[indices].transpose(0, 1)
                    for name, tensor in data.items()
                    if name != "initial_hidden"
                }
                obs = SpeciesObservation(**{name: batch.pop(name) for name in OBSERVATION_FIELDS})
                with self.autocast():
                    move_logits, msg_logits, values = self.model.forward_sequence(
                        obs, data["initial_hidden"][indices], batch["reset"]
                    )
                move_log_prob, move_entropy = action_statistics(move_logits, batch["move"])
                msg_log_prob, msg_entropy = action_statistics(msg_logits, batch["msg"])
                log_ratio = move_log_prob + msg_log_prob - batch["log_prob"]
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
                advantage = batch["advantage"]
                policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                value_loss = (values - batch["target"]).square().mean()
                move_entropy, msg_entropy = move_entropy.mean(), msg_entropy.mean()
                loss = (
                    policy_loss + cfg.value_coef * value_loss
                    - cfg.ent_coef_move * move_entropy - cfg.ent_coef_msg * msg_entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = (ratio - 1 - log_ratio).mean()
                    totals += indices.numel() * torch.stack((
                        loss, policy_loss, value_loss, move_entropy, msg_entropy, approx_kl, grad_norm,
                    ))
                samples += indices.numel()

        names = ("loss", "policy_loss", "value_loss", "move_entropy", "msg_entropy", "approx_kl", "grad_norm")
        return dict(zip(names, (totals / samples).tolist()))
