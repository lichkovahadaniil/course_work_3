"""Vectorized simultaneous-action gridworld with one row per world."""

from dataclasses import dataclass

import torch
from torch import Tensor

from config import EnvConfig, MESSAGE_COUNT, MOVE_COUNT, MOVE_OFFSETS


@dataclass(frozen=True)
class SpeciesObservation:
    vision: Tensor
    self_state: Tensor
    messages: Tensor
    msg_mask: Tensor


@dataclass(frozen=True)
class Observation:
    prey: SpeciesObservation
    predator: SpeciesObservation


@dataclass(frozen=True)
class StepInfo:
    caught: Tensor
    predator_catches: Tensor
    food_eaten: Tensor
    rnn_reset: Tensor


class BatchedPredatorPreyEnv:
    """Actions and rewards are (B, A), with prey slots before predator slots.

    Positions are (x, y). Vision is (B, N, 4, height, width).
    The step return is (observation, reward, terminated, info). A terminal row
    contains the next episode's initial observation and the just-finished
    episode's reward and events. Apply info.rnn_reset before using that observation.
    """

    def __init__(self, config: EnvConfig = EnvConfig(), *, trace_messages: bool = False) -> None:
        self.config = config
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use a CUDA build of PyTorch.")
        self.generator = torch.Generator(device=self.device).manual_seed(config.seed)
        self.channel_mode = config.channel_mode
        self.trace_messages = trace_messages
        self.message_senders: Tensor | None = None
        self.elapsed_steps = 0
        self._cells = config.grid_size**2
        self._moves = self._tensor(MOVE_OFFSETS)
        self._move_one_hot = torch.eye(MOVE_COUNT, device=self.device, dtype=torch.float32)
        self._msg_one_hot = torch.eye(MESSAGE_COUNT, device=self.device, dtype=torch.float32)
        self._vision_offsets = (
            self._offsets(config.prey_vision),
            self._offsets(config.pred_vision),
        )

        axis = torch.arange(config.grid_size - 1, device=self.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        anchors = (y * config.grid_size + x).flatten()
        patch_offsets = self._tensor([0, 1, config.grid_size, config.grid_size + 1])
        self._anchor_cells = anchors[:, None] + patch_offsets
        agents = torch.arange(config.n_agents, device=self.device)
        other_slots = torch.arange(config.n_agents - 1, device=self.device)
        self._others = other_slots + (other_slots >= agents[:, None])
        self._same_species = (agents < config.n_prey)[:, None] == (
            self._others < config.n_prey
        )
        self._other_patches = ~torch.eye(
            config.n_food_patches, device=self.device, dtype=torch.bool
        )
        self._reset_state()

    def _tensor(self, values: list | tuple) -> Tensor:
        return torch.tensor(values, device=self.device, dtype=torch.long)

    def _offsets(self, radius: int) -> Tensor:
        axis = torch.arange(-radius, radius + 1, device=self.device)
        dy, dx = torch.meshgrid(axis, axis, indexing="ij")
        return torch.stack((dx, dy), dim=-1)

    def _random_scores(self, count: int) -> Tensor:
        return torch.rand(
            (self.config.batch_size, count), device=self.device, generator=self.generator
        )

    def _ids(self, xy: Tensor) -> Tensor:
        return xy[..., 1] * self.config.grid_size + xy[..., 0]

    def _xy(self, cells: Tensor) -> Tensor:
        return torch.stack(
            (cells.remainder(self.config.grid_size), cells // self.config.grid_size), dim=-1
        )

    def _occupied(self, cells: Tensor, mask: Tensor | None = None) -> Tensor:
        # Put ignored writes in a disposable cell; duplicate writes all set True.
        width = self._cells + int(mask is not None)
        occupied = torch.zeros(
            (self.config.batch_size, width), dtype=torch.bool, device=self.device
        )
        if mask is not None:
            cells = cells.masked_fill(~mask, self._cells)
        return occupied.scatter_(1, cells, True)[:, :self._cells]

    def _sample_cells(self, blocked: Tensor, count: int) -> Tensor:
        ranked = self._random_scores(self._cells).masked_fill(blocked, -1.0)
        return ranked.topk(count, dim=1).indices

    def _refresh_food(self) -> None:
        occupied = self._occupied(self._ids(self.positions))
        empty = ~self.food_alive.any(dim=-1)
        # Each patch claims a free 2x2 footprint before the next patch is placed.
        # Worlds, candidate anchors and agents are always processed in parallel.
        for patch in range(self.config.n_food_patches):
            reserved = ~empty & self._other_patches[patch]
            reserved = reserved[..., None].expand_as(self.food_alive).flatten(1)
            blocked = occupied | self._occupied(self.food_cells.flatten(1), reserved)
            free = ~blocked[:, self._anchor_cells].any(dim=-1)
            scores = self._random_scores(self._anchor_cells.size(0)).masked_fill(~free, -1.0)
            new_cells = self._anchor_cells[scores.argmax(dim=1)]
            replacing = empty[:, patch, None]
            self.food_cells[:, patch] = torch.where(replacing, new_cells, self.food_cells[:, patch])
            self.food_alive[:, patch] |= replacing
            empty[:, patch] = False

    def _reset_state(self) -> None:
        cfg = self.config
        cells = self._random_scores(self._cells).topk(cfg.n_agents, dim=1).indices
        self.positions = self._xy(cells)
        self.food_cells = torch.zeros(
            (cfg.batch_size, cfg.n_food_patches, 4), device=self.device, dtype=torch.long
        )
        self.food_alive = torch.zeros_like(self.food_cells, dtype=torch.bool)
        self._prev_move = torch.zeros_like(cells)
        self._prev_msg = torch.zeros_like(cells)
        self.prey_energy = torch.full(
            (cfg.batch_size, cfg.n_prey), cfg.initial_prey_energy,
            device=self.device, dtype=torch.float32,
        )
        self.elapsed_steps = 0
        self._refresh_food()

    @torch.no_grad()
    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.generator.manual_seed(seed)
        self._reset_state()
        return self._observe(self.positions, self._prev_msg)

    def _vision(self, positions: Tensor, offsets: Tensor, layers: Tensor) -> Tensor:
        cells = positions[:, :, None, None] + offsets
        on_map = ((cells >= 0) & (cells < self.config.grid_size)).all(dim=-1)
        cells = self._ids(cells.clamp(0, self.config.grid_size - 1))
        batch = positions.size(0)
        gather_ids = cells.reshape(batch, 1, -1).expand(-1, 3, -1)
        objects = layers.gather(2, gather_ids).reshape(batch, 3, *cells.shape[1:])
        objects = objects.transpose(1, 2) & on_map[:, :, None]
        return torch.cat((~on_map[:, :, None], objects), dim=2).float()

    def _messages(self, send_positions: Tensor, sent: Tensor) -> tuple[Tensor, Tensor]:
        cfg = self.config
        relative = send_positions[:, self._others] - self.positions[:, :, None]
        distance_sq = relative.square().sum(dim=-1)
        symbols = sent[:, self._others]
        valid = (symbols != 0) & (distance_sq <= cfg.sound_radius**2)
        if self.channel_mode == "closed":
            valid = valid & self._same_species
        sender_slots = self._others.expand(cfg.batch_size, -1, -1)
        if cfg.max_messages < self._others.size(1):
            indices = distance_sq.masked_fill(~valid, torch.iinfo(torch.long).max)
            indices = indices.topk(cfg.max_messages, dim=-1, largest=False).indices
            valid = valid.gather(2, indices)
            symbols = symbols.gather(2, indices)
            distance_sq = distance_sq.gather(2, indices)
            relative = relative.gather(2, indices[..., None].expand(-1, -1, -1, 2))
            if self.trace_messages:
                sender_slots = sender_slots.gather(2, indices)
        if self.trace_messages:
            self.message_senders = sender_slots.masked_fill(~valid, -1)

        distances = distance_sq.float().sqrt()[..., None]
        geometry = torch.cat((relative.float(), distances), dim=-1) / cfg.sound_radius
        features = torch.cat((self._msg_one_hot[symbols], geometry), dim=-1)
        return features.masked_fill(~valid[..., None], 0.0), valid

    def _observe(self, send_positions: Tensor, sent: Tensor) -> Observation:
        split = self.config.n_prey
        cells = self._ids(self.positions)
        food = self._occupied(self.food_cells.flatten(1), self.food_alive.flatten(1))
        layers = torch.stack(
            (food, self._occupied(cells[:, :split]), self._occupied(cells[:, split:])), dim=1
        )
        state = torch.cat(
            (self._move_one_hot[self._prev_move], self._msg_one_hot[self._prev_msg]), dim=-1
        )
        messages, mask = self._messages(send_positions, sent)
        prey = SpeciesObservation(
            self._vision(self.positions[:, :split], self._vision_offsets[0], layers),
            state[:, :split], messages[:, :split], mask[:, :split],
        )
        predator = SpeciesObservation(
            self._vision(self.positions[:, split:], self._vision_offsets[1], layers),
            state[:, split:], messages[:, split:], mask[:, split:],
        )
        return Observation(prey, predator)

    @torch.no_grad()
    def step(self, move: Tensor, msg: Tensor) -> tuple[Observation, Tensor, Tensor, StepInfo]:
        """Advance all worlds using LongTensor actions on the environment device."""
        cfg = self.config
        shape = (cfg.batch_size, cfg.n_agents)
        for action in (move, msg):
            if (
                action.shape != shape
                or action.dtype != torch.long
                or action.device != self.positions.device
            ):
                raise ValueError(f"Expected {shape} long actions on {self.positions.device}")

        send_positions = self.positions
        moved = (self.positions + self._moves[move]).clamp(0, cfg.grid_size - 1)
        cells = self._ids(moved)
        prey, predators = cells.split((cfg.n_prey, cfg.n_pred), dim=1)

        collision = prey[:, :, None] == predators[:, None, :]
        caught = collision.any(dim=2)
        # A prey or food cell can pay out at most once. The lowest slot wins ties.
        predator_catches = (collision & (collision.cumsum(dim=2) == 1)).sum(dim=1)
        food_matches = (
            (prey[:, :, None] == self.food_cells.flatten(1)[:, None, :])
            & self.food_alive.flatten(1)[:, None, :]
            & ~caught[:, :, None]
        )
        food_claims = food_matches & (food_matches.cumsum(dim=1) == 1)
        food_eaten = food_claims.sum(dim=2)
        self.food_alive &= ~food_claims.any(dim=1).reshape_as(self.food_alive)

        charge = (msg != 0).float() * cfg.c_signal
        food_energy = food_eaten * cfg.prey_food_reward
        individual = (
            food_energy + (~caught) * cfg.prey_alive_reward
            + caught * cfg.prey_caught_penalty - charge[:, :cfg.n_prey]
        )
        relatives = (individual.sum(dim=1, keepdim=True) - individual) / (cfg.n_prey - 1)
        prey_reward = (cfg.prey_own_reward_weight * individual
                       + (1 - cfg.prey_own_reward_weight) * relatives)
        predator_reward = (cfg.predator_catch_reward * predator_catches
                           + cfg.predator_step_reward - charge[:, cfg.n_prey:])
        reward = torch.cat((prey_reward, predator_reward), dim=1)
        self.prey_energy = (
            self.prey_energy + food_energy - charge[:, :cfg.n_prey]
        ).masked_fill(caught, cfg.initial_prey_energy)

        self.elapsed_steps += 1
        done = self.elapsed_steps == cfg.max_steps
        terminated = torch.full((cfg.batch_size,), done, device=self.device, dtype=torch.bool)
        rnn_reset = torch.cat((caught, torch.zeros_like(predators, dtype=torch.bool)), dim=1)
        if done:
            self._reset_state()
            observation = self._observe(self.positions, self._prev_msg)
            rnn_reset = torch.ones_like(rnn_reset)
        else:
            still_present = ~rnn_reset
            blocked = (self._occupied(cells, still_present)
                       | self._occupied(self.food_cells.flatten(1), self.food_alive.flatten(1)))
            candidates = self._sample_cells(blocked, cfg.n_prey)
            respawn = candidates.gather(1, (caught.cumsum(dim=1) - 1).clamp_min(0))
            prey = torch.where(caught, respawn, prey)
            self.positions = self._xy(torch.cat((prey, predators), dim=1))
            self._prev_move = move.masked_fill(rnn_reset, 0)
            self._prev_msg = msg.masked_fill(rnn_reset, 0)
            self._refresh_food()
            observation = self._observe(send_positions, msg)
        return observation, reward, terminated, StepInfo(
            caught, predator_catches, food_eaten, rnn_reset
        )
