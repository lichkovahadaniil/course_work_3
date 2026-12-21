"""Continuous multi-agent integration of the two trained signalling policies."""
from pathlib import Path

import torch
from torch.nn.functional import normalize

from config import EnvConfig
from env import BatchedPredatorPreyEnv
from wolf_lesson import WolfCaller, load_hare

WOLF = Path(__file__).parent / 'runs/wolf_lure_v2_93/wolf.pt'
WINDOW = 8


def nearest(vision, offsets):
    cells = vision.flatten(-2)
    xy = offsets.flatten(0, 1)
    idx = (xy.abs().sum(-1) + 100 * (1 - cells)).argmin(-1)
    return xy[idx] * cells.any(-1, keepdim=True)


class Ecosystem:
    """One step per tick. All worlds share weights, never individual memories."""
    def __init__(self, batch=1, seed=42, hare_seed=42, device='cpu',
                 steps=300, hares=6, wolves=1, patches=2, wolf_path=WOLF, hare=None):
        if wolves < 1:
            raise ValueError('Expected at least one wolf')
        self.cfg = EnvConfig(version=2, symbols=3 if hare is None else hare.weights.numel()-2, grid_size=15, n_prey=hares,
            n_pred=wolves, n_food_patches=patches, max_messages=hares+wolves-1,
            batch_size=batch, seed=seed, device=device, prey_vision=2,
            sound_radius=8., max_steps=steps, wolf_limit=60)
        self.env = BatchedPredatorPreyEnv(self.cfg, trace_messages=True)
        self.hare = load_hare(hare_seed, device) if hare is None else hare
        self.wolf = WolfCaller().to(device)
        state = torch.load(wolf_path, map_location=device, weights_only=True)
        self.wolf.load_state_dict(state['policy'])
        self.wolf.eval().requires_grad_(False)
        self.axes = self.env._moves.float()
        # Evaluation only. Never used to select a move or a call.
        self.food_code, self.alarm_code = self.hare.sender(torch.eye(2, device=device)).argmax(-1)
        self.rng = torch.Generator(device=device)
        self.reset(seed)

    def clear_memory(self):
        c = self.cfg
        def zeros(n, *shape):
            return torch.zeros(c.batch_size, n, *shape, device=c.device, dtype=torch.long)
        self.history = zeros(c.n_pred, c.symbols, 2)
        self.phase = zeros(c.n_pred)
        self.choice = zeros(c.n_pred)
        self.cooldown = zeros(c.n_prey)
        self.source = zeros(c.n_prey, 2)
        self.sound = zeros(c.n_prey, c.symbols).float()
        self.ttl = zeros(c.n_prey)
        self.sender = zeros(c.n_prey) - 1  # instrumentation only
        self.context = zeros(c.n_agents)
        self.follow = zeros(c.n_prey)
        self.follow_age = zeros(c.n_prey)
        self.luring_wolf = zeros(c.n_prey)
        self.announced = zeros(c.n_agents, c.n_food_patches)
        self.destination = zeros(c.n_prey, c.n_food_patches)

    def reset(self, seed):
        self.rng.manual_seed(seed)
        self.clear_memory()
        self.obs = self.env.reset(seed)
        return self.obs

    def choose(self, logits):
        u = torch.rand(logits.shape, device=logits.device, generator=self.rng)
        return (logits - (-u.clamp_min(1e-8).log()).log()).argmax(-1)

    def receive(self):
        obs = self.obs.prey
        valid = obs.msg_mask
        slot = obs.messages[..., -1].masked_fill(~valid, torch.inf).argmin(-1, keepdim=True)
        packet = obs.messages.gather(2, slot[..., None].expand(-1, -1, -1, self.cfg.symbols+3)).squeeze(2)
        new = valid.any(-1)
        pos = self.env.positions[:, :self.cfg.n_prey]
        origin = pos + (packet[..., -3:-1] * self.cfg.sound_radius).round().long()
        self.source = torch.where(new[..., None], origin, self.source)
        self.sound = torch.where(new[..., None], packet[..., :-3], self.sound)
        self.ttl = torch.where(new, WINDOW, self.ttl)
        # Metadata is kept separate from features and movement decisions.
        sender = self.env.message_senders[:, :self.cfg.n_prey].gather(2, slot).squeeze(2)
        self.sender = torch.where(new, sender, self.sender)
        self.incoming = sender.masked_fill(~new, -1)
        return new

    def rabbits(self):
        e, c = self.env, self.cfg
        pos = e.positions[:, :c.n_prey]
        vision = self.obs.prey.vision[:, :, 1::2]
        visible = nearest(vision, e._vision_offsets[0])
        food, threat = vision.any((-2, -1)).unbind(-1)
        hungry = e.age >= c.satiety
        # Threats take precedence when the scout sees both.
        invite = food & ~threat & ~hungry
        cue = torch.stack((invite, threat), -1).float()
        msg = self.choose(self.hare.sender(cue))
        msg = msg * ((threat & (self.cooldown <= 1)) | (invite & (self.cooldown == 0)))
        self.cooldown = torch.where(msg > 0, 3, (self.cooldown - 1).clamp_min(0))
        visible[:, :, 0] *= hungry[..., None]
        bearing = normalize((self.source - pos).float(), dim=-1)
        audio = self.sound[..., None] * bearing[:, :, None]
        audio *= ((self.ttl > 0) & ~(food & hungry & ~threat))[..., None, None]
        features = torch.cat((visible.sign().float(), audio), 2) @ self.axes.T
        scores = self.hare(features.transpose(-1, -2))
        outside = ((pos[:, :, None] + e._moves < 0) |
                   (pos[:, :, None] + e._moves >= c.grid_size)).any(-1)
        move = self.choose(scores.masked_fill(outside, -torch.inf))
        return move, msg, invite, threat, food, hungry

    def wolf_action(self):
        return self.choose(self.wolf(self.history))

    def predators(self):
        e = self.env
        view = self.obs.predator.vision
        delta = nearest(view[:, :, 2], e._vision_offsets[1])
        distance = delta.abs().sum(-1)
        ready = self.phase == 0
        # Patrol until prey is seen outside its own sight. Avoid calling near food.
        r = self.cfg.pred_vision
        k = self.cfg.prey_vision
        local_food = view[:, :, 1, r-k:r+k+1, r-k:r+k+1].any((-2, -1))
        start = ready & (delta.abs().amax(-1) > k) & ~local_food
        self.choice = torch.where(start, self.wolf_action(), self.choice)
        msg = self.choice * start
        patrol = self.choose(torch.zeros(*distance.shape, 4, device=e.device)) + 1
        move = torch.where(distance > 0, (delta.float() @ self.axes.T).argmax(-1), patrol)
        wait = start | (self.phase > WINDOW-2) | (distance == 1)
        return move.masked_fill(wait, 0), msg, start

    @torch.no_grad()
    def step(self):
        e, n = self.env, self.cfg.n_prey
        new = self.receive()
        move, msg, invite, threat, food, hungry = self.rabbits()
        chase, call, start = self.predators()
        # Trace only newly received calls and initially invisible events.
        delta = self.source - e.positions[:, :n]
        dot = (delta * e._moves[move]).sum(-1)
        kind = self.context.gather(1, self.sender.clamp_min(0))
        toward = new & (dot > 0)
        symbol = self.sound.argmax(-1)
        food_step = toward & (kind == 1) & hungry & ~food & (symbol == self.food_code)
        advertised = self.announced.gather(1, self.sender.clamp_min(0)[..., None].expand_as(self.destination))
        self.destination = torch.where(new[..., None], advertised, self.destination)
        in_view = e._distance_to_food(e.positions) <= self.cfg.prey_vision
        self.announced = e.food_generation[:, None] * in_view
        flee = new & (kind == 2) & ~threat & (dot < 0) & (symbol == self.alarm_code)
        lure = toward & (kind == 3) & ~threat & ~food & (symbol == self.food_code)
        self.luring_wolf = torch.where(lure, self.sender-n, self.luring_wolf)
        self.follow = torch.where(new, food_step.long() + 2*flee.long() + 3*lure.long(), self.follow)
        self.follow_age = torch.where(new, WINDOW, self.follow_age)
        self.context = torch.cat((invite.long() + 2*threat.long(), 3*start.long()), 1)
        self.moves = torch.cat((move, chase), 1)
        self.messages = torch.cat((msg, call), 1)
        after = (e.positions + e._moves[self.moves]).clamp(0, self.cfg.grid_size-1)
        same_wolf = (after[:, :n] == after[:, n:].gather(
            1, self.luring_wolf[..., None].expand(-1, -1, 2))).all(-1)
        on_patch = (e._ids(after[:, :n])[:, :, None, None] == e.food_cells[:, None]).any(-1)
        same_patch = (on_patch & (self.destination == e.food_generation[:, None])).any(-1)
        self.obs, _, done, info = e.step(self.moves, self.messages)
        lost = info.rnn_reset[:, :n]
        wolf_dead = info.starved[:, n:]
        # The call is heard only on the next tick. Count subsequent captures.
        won = info.predator_catches > 0
        finish = (self.phase > 0) & (won | (self.phase == 1) | wolf_dead)
        index = 2*self.choice + won.long()
        self.history.flatten(2).scatter_add_(2, index[..., None], finish.long()[..., None])
        self.history.masked_fill_(wolf_dead[..., None, None], 0)
        self.phase = torch.where(start, WINDOW, (self.phase-1).clamp_min(0))
        self.phase.masked_fill_(finish | wolf_dead, 0)
        near = (delta - e._moves[move]).abs().amax(-1) <= self.cfg.prey_vision
        # Counts describe sequences, not counterfactual effects.
        events = dict(invitations=invite & (msg > 0), warnings=threat & (msg > 0),
            hunts=start, wolf_calls=call > 0, imitations=call == self.food_code, food_step=food_step, flee=flee, lure=lure,
            ate_near_call=(self.follow == 1) & near & same_patch & info.food_eaten.bool(),
            survived_warning=(self.follow == 2) & (self.follow_age == 1)
                             & ~info.caught & ~info.starved[:, :n],
            caught_after_lure=(self.follow == 3) & info.caught & same_wolf,
            food=info.food_eaten, caught=info.caught, hunger=info.starved[:, :n],
            completed=finish, hunt_wins=finish & won)
        self.ttl = (self.ttl-1).clamp_min(0).masked_fill(lost, 0)
        self.follow_age = (self.follow_age-1).clamp_min(0)
        self.follow.masked_fill_(lost | (self.follow_age == 0) |
                                 ((self.follow == 1) & info.food_eaten.bool()), 0)
        self.follow.masked_fill_((self.follow == 3) & wolf_dead.gather(1, self.luring_wolf), 0)
        self.cooldown.masked_fill_(lost, 0)
        if e.elapsed_steps == 0:
            self.clear_memory()
        return events, done, info


