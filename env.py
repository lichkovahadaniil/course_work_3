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
    starved: Tensor | None = None
    helped: Tensor | None = None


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
        self.listen = self.broadcast = True
        self.mute_delivery = False
        self.trace_messages = trace_messages
        self.message_senders: Tensor | None = None
        self.elapsed_steps = 0
        self._cells = config.grid_size**2
        self._moves = self._tensor(MOVE_OFFSETS)
        self._move_one_hot = torch.eye(MOVE_COUNT, device=self.device, dtype=torch.float32)
        self._msg_one_hot = torch.eye(config.symbols, device=self.device, dtype=torch.float32)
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
            if self.config.version == 2:
                self.food_generation[:, patch] += replacing[:, 0]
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
        if cfg.version == 2:
            self.food_generation = torch.zeros(
                (cfg.batch_size, cfg.n_food_patches), device=self.device, dtype=torch.long
            )
        self._prev_move = torch.zeros_like(cells)
        self._prev_msg = torch.zeros_like(cells)
        self.prey_energy = torch.full(
            (cfg.batch_size, cfg.n_prey), cfg.initial_prey_energy,
            device=self.device, dtype=torch.float32,
        )
        self.elapsed_steps = 0
        self._refresh_food()
        if cfg.version == 2:
            self.age = torch.randint(cfg.satiety+1, (cfg.batch_size,cfg.n_prey),
                                     generator=self.generator,device=self.device)
            self.health = torch.full_like(self.age,cfg.hp*10)
            self.wolf_age = torch.zeros_like(cells[:,cfg.n_prey:])
            self.just_born = torch.zeros_like(cells,dtype=torch.bool)
            self.ttl = torch.zeros((*self.age.shape,cfg.n_food_patches),device=self.device,dtype=torch.long)
            self.owner = torch.zeros_like(self.ttl)
            self.paid = torch.zeros_like(self.ttl,dtype=torch.bool)
            self.initial_feedback_paid = torch.zeros(cfg.batch_size,device=self.device,dtype=torch.bool)
            if cfg.scenario.startswith('information_gap'):
                self._setup_information_gap()

    def _setup_information_gap(self, sides: Tensor | None = None,
                               rotations: Tensor | None = None) -> None:
        """Set up balanced initial contexts; all subsequent actions stay free."""
        b = self.config.batch_size
        if sides is None:
            sides = torch.randint(2, (b,), generator=self.generator, device=self.device)
        if rotations is None:
            rotations = (torch.zeros(b,dtype=torch.long,device=self.device)
                         if self.config.scenario in ('information_gap_blind_fixed','information_gap_blind_fixed_urgent',
                                                     'information_gap_blind_fixed_shifted_urgent',
                                                     'information_gap_fixed_urgent')
                         else torch.randint(int(self.config.exclude_zero_rotation),4,(b,),
                                            generator=self.generator,device=self.device))
        agents = self._tensor([[7,7], [7,3], [0,0], [14,0], [0,14], [14,14]])
        agents = agents.unsqueeze(0).expand(b, -1, -1)
        x = torch.where(sides == 0, 4, 9)
        y = torch.full_like(x, 7)
        target = torch.stack((torch.stack((x,y),-1), torch.stack((x+1,y),-1),
                              torch.stack((x,y+1),-1), torch.stack((x+1,y+1),-1)),1)
        other = self._tensor([[0,12],[1,12],[0,13],[1,13]]).unsqueeze(0).expand(b,-1,-1)
        def rotate(points: Tensor) -> Tensor:
            p = points - 7
            for k in range(1, 4):
                q = p
                for _ in range(k):
                    q = torch.stack((-q[...,1], q[...,0]), -1)
                if k == 1:
                    result = points.clone()
                result = torch.where((rotations == k)[:,None,None], q+7, result)
            return result
        self.positions = rotate(agents)
        self.food_cells = self._ids(rotate(torch.cat((target,other),1))).reshape(b,2,4)
        if self.config.scenario == 'information_gap_blind_fixed_shifted_urgent':
            # Translate only the local interaction, not the distant corner agents
            # and far patch. This preserves the cue and leaves all cells on-map.
            index=torch.randint(14,(b,),generator=self.generator,device=self.device)
            index += (index>=7).long()  # exclude the original zero displacement
            dx=index.remainder(5)-2
            dy=index.div(5,rounding_mode='floor')-1
            shift=torch.stack((dx,dy),-1)
            self.positions[:,:2] += shift[:,None,:]
            self.food_cells[:,0] = self._ids(self._xy(self.food_cells[:,0])+shift[:,None,:])
        self.food_alive.fill_(True)
        self.age[:,0] = 0
        hunger = 30 if self.config.scenario.endswith('_urgent') else 10
        self.age[:,1] = self.config.satiety + hunger
        self.health[:,1] = (self.config.hp*10 - self.config.damage*hunger
                            - self.config.increment*hunger*(hunger-1)//2)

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
        if cfg.muted:
            valid.zero_()
        if cfg.version == 2:
            valid &= ~self.just_born[..., None]
            if not self.listen:
                valid[:, cfg.n_prey:] &= self._same_species[cfg.n_prey:]
            if not self.broadcast or cfg.stage == "listen":
                valid[:, :cfg.n_prey] &= self._same_species[:cfg.n_prey]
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
        if cfg.message_geometry=='none':
            geometry.zero_()
        elif cfg.message_geometry=='bearing':
            geometry=torch.cat((relative.float()/distances.clamp_min(1),torch.zeros_like(distances)),-1)
        features = torch.cat((self._msg_one_hot[symbols], geometry), dim=-1)
        return features.masked_fill(~valid[..., None], 0.0), valid

    def _observe(self, send_positions: Tensor, sent: Tensor) -> Observation:
        self.origin = send_positions
        split = self.config.n_prey
        cells = self._ids(self.positions)
        food = self._occupied(self.food_cells.flatten(1), self.food_alive.flatten(1))
        layers = torch.stack(
            (food, self._occupied(cells[:, :split]), self._occupied(cells[:, split:])), dim=1
        )
        state = torch.cat(
            (self._move_one_hot[self._prev_move], self._msg_one_hot[self._prev_msg]), dim=-1
        )
        if self.config.version == 2:
            c = self.config
            hunger = (self.age-c.satiety).clamp_min(0)
            prey_state = torch.stack((self.health/(10*c.hp),
                                      (c.satiety-self.age).clamp_min(0)/max(c.satiety,1),
                                      (hunger/(1+hunger))), -1)
            left = 1-self.wolf_age/c.wolf_limit
            wolf_state = torch.stack((left, left*0, 1-left), -1)
            state = torch.cat((state,torch.cat((prey_state,wolf_state),1)), -1)
        messages, mask = self._messages(send_positions, sent)
        prey_vision = self._vision(self.positions[:, :split], self._vision_offsets[0], layers)
        if self.config.scenario.startswith('information_gap'):
            # Agent 1 sees food only within radius 1. Walls and animals keep the
            # standard field of view; the role is an explicit curriculum aid.
            visible = self._vision_offsets[0].abs().amax(-1) <= self.config.gap_listener_food_vision
            prey_vision[:,1,1] *= visible
            if self.config.scenario.startswith('information_gap_blind'):
                prey_vision[:,1,2] = 0
        prey = SpeciesObservation(
            prey_vision,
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

        if cfg.version == 2:
            return self._research_step(move,msg)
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

    def _distance_to_food(self, pos):
        delta = self._xy(self.food_cells)[:, None] - pos[:, :, None, None]
        return delta.abs().amax(-1).masked_fill(~self.food_alive[:, None], self.config.grid_size+1).amin(-1)

    def _research_step(self, move, msg):
        c = self.config
        n = c.n_prey
        origin = self.positions
        hungry = self.age >= c.satiety
        near = self._distance_to_food(origin[:, :n])
        closest, patch = near.min(-1)
        calling = (~hungry & (msg[:, :n] != 0)
                   & (closest <= min(c.invite_radius,c.prey_vision)))
        moved = (origin + self._moves[move]).clamp(0,c.grid_size-1)
        cells = self._ids(moved)
        collision = cells[:, :n, None] == cells[:, None, n:]
        caught = collision.any(2)
        catches = (collision & (collision.cumsum(2)==1)).sum(1)
        matches = ((cells[:, :n,None,None] == self.food_cells[:,None])
                   & self.food_alive[:,None] & (hungry & ~caught)[...,None,None])
        claims = matches & (matches.cumsum(1)==1)
        ate_patch = claims.any(-1)
        ate = ate_patch.any(-1)
        self.food_alive &= ~claims.any(1)
        replaced = ~self.food_alive.any(-1)
        self.age = (self.age+1).masked_fill(ate,0)
        k = (self.age-c.satiety).clamp_min(0)
        self.health = c.hp*10 - c.damage*k - c.increment*k*(k-1)//2
        self.wolf_age = (self.wolf_age+1).masked_fill(catches>0,0)
        starved = torch.cat(((self.health<=0) & ~caught,self.wolf_age>=c.wolf_limit),1)
        dead = starved.clone()
        dead[:, :n] |= caught
        lost = dead[:, :n]
        # Slots are (listener, patch). A patch only loses carrots within a
        # generation. Invalidate all references before replacing its footprint.
        valid = (self.ttl>0) & ~lost.gather(1,self.owner.flatten(1)).view_as(self.ttl)
        credited = valid & ate_patch & ~self.paid.gather(1,self.owner)
        hits = torch.zeros_like(self.ttl).scatter_add_(1,self.owner,credited.long())
        helped = hits.gt(0).sum(-1)
        self.paid |= hits>0
        self.ttl = (self.ttl-1).clamp_min(0).masked_fill(
            ~valid | (lost | ate)[...,None] | self.paid.gather(1,self.owner) | replaced[:,None],0)
        self.paid &= ~(replaced[:,None] | lost[...,None])

        reward = torch.cat((
            ate*c.prey_food_reward + helped*c.help_reward + ~lost*c.prey_alive_reward
            + caught*c.prey_caught_penalty,
            catches*c.predator_catch_reward + c.predator_step_reward),1)
        reward += starved*c.starvation - (msg!=0)*c.c_signal
        if c.initial_help_feedback:
            initial_success = ate_patch[:,1,0]
            initial_failure = starved[:,1]
            first_outcome = (initial_success | initial_failure) & ~self.initial_feedback_paid
            feedback = (initial_success.float()-initial_failure.float())*first_outcome*c.initial_help_feedback
            reward[:,0] += feedback
            self.initial_feedback_paid |= first_outcome
        self.elapsed_steps += 1
        end = self.elapsed_steps == c.max_steps
        done = torch.full((c.batch_size,),end,device=self.device,dtype=torch.bool)
        if end:
            self._reset_state()
            obs = self._observe(self.positions,self._prev_msg)
            reset = torch.ones_like(dead)
        else:
            reset = self.just_born = dead
            self.age.masked_fill_(lost,0)
            self.health.masked_fill_(lost,c.hp*10)
            self.wolf_age.masked_fill_(dead[:,n:],0)
            blocked = (self._occupied(cells,~dead)
                       | self._occupied(self.food_cells.flatten(1),self.food_alive.flatten(1)))
            spawn = self._sample_cells(blocked,c.n_agents)
            self.positions = self._xy(torch.where(dead,spawn,cells))
            self._prev_move = move.masked_fill(dead,0)
            self._prev_msg = msg.masked_fill(dead,0)
            self._refresh_food()
            obs = self._observe(origin,self._prev_msg)
            # Recover sender IDs from the same slots that delivered the packet.
            heard = torch.zeros_like(dead[:,None,:].expand(-1,n,-1)).scatter_(
                2,self._others[:n].expand(c.batch_size,-1,-1),obs.prey.msg_mask)
            distance = self._distance_to_food(self.positions[:,:n])
            unseen = distance > c.prey_vision
            if c.scenario.startswith('information_gap'):
                unseen[:,1] = distance[:,1] > c.gap_listener_food_vision
            active = (calling & ~lost)[...,None] & ~self.paid
            active &= patch[...,None] == torch.arange(c.n_food_patches,device=self.device)
            if self.mute_delivery:
                heard.zero_()
            eligible = heard[:,:,:n,None] & active[:,None]
            found, sender = eligible.long().max(2)
            new = ((self.ttl==0) & found.bool() & unseen & ~replaced[:,None]
                   & (self.age>=c.satiety)[...,None] & ~ate[...,None])
            self.owner = torch.where(new,sender,self.owner)
            self.ttl.masked_fill_(new,c.invite_window)
        return obs,reward,done,StepInfo(caught,catches,ate.long(),reset,starved,helped)


def stage_actions(config, obs, move, msg):
    """Scripted wolf pursues nearest visible prey, otherwise walks randomly."""
    if config.version != 2:
        return move, msg
    n = config.n_prey
    if config.stage == "chase":
        r = config.pred_vision
        side = 2*r+1
        prey = obs.predator.vision[:,:,2].flatten(2).bool()
        index = torch.arange(side*side,device=move.device)
        cost = (index%side-r).abs() + (index//side-r).abs()
        target = cost.expand_as(prey).masked_fill(~prey,side+1).argmin(-1)
        dx, dy = target%side-r, target//side-r
        pursue = torch.where(dx.abs()>dy.abs(),3+(dx>0).long(),1+(dy>0).long())
        move[:,n:] = torch.where(prey.any(-1),pursue,torch.randint_like(target,1,5))
    if config.stage in ("chase","listen"):
        msg[:,n:] = 0
    if config.muted:
        msg.zero_()
    return move,msg
