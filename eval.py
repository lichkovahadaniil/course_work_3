"""Evaluate a trained checkpoint under normal, muted and shuffled communication."""

import argparse
import csv
from dataclasses import replace
import json
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from config import EnvConfig, MESSAGE_COUNT, MOVE_OFFSETS
from env import stage_actions, BatchedPredatorPreyEnv, Observation, SpeciesObservation
from metrics import communication_report
from models import PredatorNet, PreyNet
from ppo import sample_action
from history import track_run


Intervention = Literal["normal", "muted", "shuffled"]
INTERVENTIONS = ("normal", "muted", "shuffled")


class Policies:
    def __init__(self, checkpoint: Path, device: str) -> None:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if not isinstance(saved, dict) or saved.get("format_version") not in (1,2,'prey-only-v1'):
            raise ValueError("Unsupported training checkpoint format")
        self.config = replace(EnvConfig(**saved["env_config"]), device=device)
        attention = saved["ppo_config"]["use_attention"]
        self.prey = PreyNet(self.config.prey_vision, attention,self.config).to(device).eval()
        self.predator = (PredatorNet(self.config.pred_vision, attention,self.config).to(device).eval()
                         if self.config.n_pred else None)
        self.prey.load_state_dict(saved["prey_model"])
        if self.predator is not None:
            self.predator.load_state_dict(saved["predator_model"])
        self.world_steps = saved["world_steps"]

    def reset_memory(self, batch: int) -> None:
        self.prey_memory = self.prey.initial_hidden(batch, self.config.n_prey)
        self.predator_memory = (self.predator.initial_hidden(batch, self.config.n_pred)
                                if self.predator is not None else self.prey.initial_hidden(batch,0))

    @torch.no_grad()
    def act(self, obs: Observation) -> tuple[Tensor, Tensor]:
        prey_move, prey_msg, _, self.prey_memory = self.prey(obs.prey, self.prey_memory)
        if self.predator is None:
            return sample_action(prey_move)[0],sample_action(prey_msg)[0]
        pred_move, pred_msg, _, self.predator_memory = self.predator(obs.predator, self.predator_memory)
        move = torch.cat((sample_action(prey_move)[0], sample_action(pred_move)[0]), dim=1)
        msg = torch.cat((sample_action(prey_msg)[0], sample_action(pred_msg)[0]), dim=1)
        return stage_actions(self.config,obs,move,msg)

    def clear_memory(self, reset: Tensor) -> None:
        prey, pred = reset.split((self.config.n_prey, self.config.n_pred), dim=1)
        self.prey_memory = self.prey_memory.masked_fill(prey[..., None], 0.0)
        self.predator_memory = self.predator_memory.masked_fill(pred[..., None], 0.0)


class EvaluationChannel:
    """Transform incoming packets while preserving geometry and sender slots."""

    def __init__(self, mode: Intervention, batch: int, device: torch.device, seed: int) -> None:
        self.mode = mode
        self.history = torch.zeros((batch, MESSAGE_COUNT - 1), device=device)
        self.rng = torch.Generator(device=device).manual_seed(seed ^ 0x4CF5AD43)

    @staticmethod
    def _mute(species: SpeciesObservation) -> SpeciesObservation:
        return replace(species, messages=torch.zeros_like(species.messages),
                       msg_mask=torch.zeros_like(species.msg_mask))

    @staticmethod
    def _relabel(species: SpeciesObservation, slots: Tensor, replacement: Tensor) -> SpeciesObservation:
        symbols = replacement.gather(1, slots.clamp_min(0).flatten(1)).reshape_as(slots)
        one_hot = torch.nn.functional.one_hot(symbols, species.messages.size(-1)-3).to(species.messages.dtype)
        messages = torch.cat((one_hot, species.messages[..., -3:]), dim=-1)
        return replace(species, messages=messages.masked_fill(~species.msg_mask[..., None], 0.0))

    def remember(self, last_sent: Tensor) -> None:
        self.history += (
            last_sent[..., None] == torch.arange(1, MESSAGE_COUNT, device=last_sent.device)
        ).sum(dim=1)

    def apply(
        self, obs: Observation, senders: Tensor | None, last_sent: Tensor
    ) -> Observation:
        if self.mode == "no_geometry":
            def hide(species):
                masked = species.messages.clone()
                masked[..., -3:]=0
                return replace(species,messages=masked)
            return Observation(hide(obs.prey),hide(obs.predator))
        if self.mode == "normal":
            return obs
        if self.mode == "muted":
            return Observation(self._mute(obs.prey), self._mute(obs.predator))
        if senders is None:
            raise ValueError("Enable env trace_messages for the shuffled intervention")

        # Sample from symbols emitted on earlier ticks of the same episode.
        # If there is no history yet, draw a uniform active symbol.
        weights = torch.where(self.history.sum(1, keepdim=True) > 0, self.history, 1.0)
        weights = weights[:,:obs.prey.messages.size(-1)-4]
        cdf = weights.cumsum(dim=1)
        draw = torch.rand(last_sent.shape, device=last_sent.device, generator=self.rng)
        draw *= cdf[:, -1:]
        symbols = 1 + (cdf[:, None, :-1] <= draw[..., None]).sum(dim=-1)
        self.remember(last_sent)
        prey_slots, pred_slots = senders.split((obs.prey.vision.size(1), obs.predator.vision.size(1)), dim=1)
        return Observation(self._relabel(obs.prey, prey_slots, symbols),
                           self._relabel(obs.predator, pred_slots, symbols))


def packet_symbols(obs: Observation) -> Tensor:
    return torch.cat([
        species.messages[..., :-3].argmax(dim=-1).masked_fill(~species.msg_mask, 0)
        for species in (obs.prey, obs.predator)
    ], dim=1)


@torch.no_grad()
def collect_episodes(
    policies: Policies, config: EnvConfig, mode: Intervention,
) -> dict[str, np.ndarray]:
    torch.manual_seed(config.seed)
    env = BatchedPredatorPreyEnv(config, trace_messages=True)
    env.listen = mode != "no_listen"
    env.broadcast = mode != "no_broadcast"
    raw = env.reset(seed=config.seed)
    policies.reset_memory(config.batch_size)
    channel = EvaluationChannel("normal" if mode in ("no_listen","no_broadcast") else mode, config.batch_size, env.positions.device, config.seed)
    last_sent = torch.zeros((config.batch_size, config.n_agents), dtype=torch.long, device=env.device)
    batch = torch.arange(config.batch_size, device=env.device)[:, None, None]
    moves = torch.tensor(MOVE_OFFSETS, device=env.device)
    n_prey = config.n_prey
    timeline: dict[str, list[Tensor]] = {}
    for _ in range(config.max_steps):
        senders = env.message_senders
        assert senders is not None
        obs = channel.apply(raw, senders, last_sent)
        move, msg = policies.act(obs)
        prey_pos = env.positions[:, :n_prey]
        pred_pos = env.positions[:, n_prey:]
        near = (pred_pos[:, :, None] - prey_pos[:, None, :]).square().sum(dim=-1)
        tx_pos = env.origin[batch, senders[:, :n_prey].clamp_min(0)]
        next_prey = (prey_pos + moves[move[:, :n_prey]]).clamp(0, config.grid_size - 1)
        toward = ((tx_pos - next_prey[:, :, None]).square().sum(dim=-1)
                  < (tx_pos - prey_pos[:, :, None]).square().sum(dim=-1))
        record = {
            "prey_msg": msg[:, :n_prey],
            "predator_msg": msg[:, n_prey:],
            "prey_predator_visible": raw.prey.vision[:, :, 3].flatten(2).bool().any(dim=-1),
            "prey_food_visible": raw.prey.vision[:, :, 1].flatten(2).bool().any(dim=-1),
            "predator_food_visible": raw.predator.vision[:, :, 1].flatten(2).bool().any(dim=-1),
            "predator_near_prey": (near <= config.sound_radius**2).any(dim=-1),
            "senders": senders.to(torch.int16),
            "raw_symbols": packet_symbols(raw).to(torch.int8),
            "heard_symbols": packet_symbols(obs).to(torch.int8),
            "move": move.to(torch.int8),
            "moved_toward_sender": toward,
        }
        env.mute_delivery = mode == "muted"
        raw, _, _, info = env.step(move, msg)
        if info.starved is not None:
            record.update(starved=info.starved, helped=info.helped)
        record["caught"] = info.caught
        record["food_eaten"] = info.food_eaten
        for name, value in record.items():
            timeline.setdefault(name, []).append(value)
        policies.clear_memory(info.rnn_reset)
        last_sent = msg

    return {name: torch.stack(values, dim=1).cpu().numpy() for name, values in timeline.items()}


def evaluate(
    policies: Policies, episodes: int, batch_size: int, seed: int, channel_mode: str,
    minimum_support: int,
) -> dict:
    runs = {}
    modes = INTERVENTIONS + (("no_geometry",) if policies.config.version==2 else ())
    if policies.config.version==2 and channel_mode=="open":
        modes += ("no_listen","no_broadcast")
    for mode in modes:
        parts = []
        for offset in range(0, episodes, batch_size):
            config = replace(
                policies.config, batch_size=min(batch_size, episodes - offset),
                seed=seed + offset, channel_mode=channel_mode,
            )
            parts.append(collect_episodes(policies, config, mode))
        runs[mode] = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
        print(f"{mode}: {episodes} episodes completed", flush=True)
    report = communication_report(runs, seed, policies.config.n_prey, minimum_support)
    return {
        "evaluation_version": 2,
        "interpretation": {
            "cic": "Packet/action mutual information is observational. Use paired effects for causal response.",
            "hunger": "Hunger groups are observed states. Raw group contrasts may differ in distance and context.",
            "marker_minimum_lift": 0.05,
        },
        "checkpoint_world_steps": policies.world_steps,
        "episodes_per_mode": episodes,
        "episode_outcomes": {
            mode: {
                **({"hare_starvation":data["starved"][...,:policies.config.n_prey].sum((1,2)).tolist(),
                    "wolf_starvation":data["starved"][...,policies.config.n_prey:].sum((1,2)).tolist(),
                    "helped":data["helped"].sum((1,2)).tolist()}
                   if "starved" in data else {}),
                "catches": data["caught"].sum(axis=(1, 2)).tolist(),
                "food_eaten": data["food_eaten"].sum(axis=(1, 2)).tolist(),
                "prey_signal_rate": (data["prey_msg"] != 0).mean(axis=(1, 2)).tolist(),
                "predator_signal_rate": ((data["predator_msg"] != 0).mean(axis=(1, 2)).tolist()
                                         if data["predator_msg"].size else None),
            }
            for mode, data in runs.items()
        },
        "max_episode_steps": policies.config.max_steps,
        "channel_mode": channel_mode,
        "seed": seed,
        "batch_size": batch_size,
        **report,
    }


def write_report(report: dict, directory: Path) -> None:
    def flatten(node, prefix=""):
        for key, value in node.items():
            metric = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                yield from flatten(value, metric)
            elif not isinstance(value, list):
                yield metric, value

    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "metrics.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, allow_nan=False, indent=2)
        output.write("\n")
    with (directory / "metrics.csv").open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("mode", "metric", "value"))
        for mode, results in report["modes"].items():
            writer.writerows((mode, metric, value) for metric, value in flatten(results))
        writer.writerows(("paired", metric, value) for metric,value in flatten(report.get("paired",{})))
        writer.writerows(("hunger_adjusted", metric, value)
                         for metric,value in flatten(report.get("hunger_distance_adjusted",{})))
        writer.writerows(("comparison", metric, value) for metric, value in flatten(report["comparisons"]))
        writer.writerows(("normal_marker", metric, value)
                         for metric, value in flatten(report["normal_channel_markers"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--channel-mode", choices=("open", "closed"))
    parser.add_argument("--minimum-symbol-support", type=int, default=30)
    args = parser.parse_args()
    if args.episodes < 2 or args.batch_size < 1 or args.minimum_symbol_support < 1:
        parser.error("Need at least two episodes and positive batch size and symbol support")
    directory = args.output or args.checkpoint.parent.parent / "evaluation"
    if directory.exists():
        parser.error(f"Output directory already exists: {directory}")
    if args.device=="cpu":
        torch.set_num_threads(1)
    with track_run("evaluation", directory, {
        "checkpoint": str(args.checkpoint), "episodes": args.episodes,
        "batch_size": args.batch_size, "seed": args.seed,
        "device": args.device, "channel_mode_override": args.channel_mode,
        "minimum_symbol_support": args.minimum_symbol_support,
    }) as result:
        policies = Policies(args.checkpoint, args.device)
        channel_mode = args.channel_mode or policies.config.channel_mode
        report = evaluate(policies, args.episodes, args.batch_size, args.seed, channel_mode,
                          args.minimum_symbol_support)
        report['checkpoint_sha256']=sha256(args.checkpoint.read_bytes()).hexdigest()
        report['evaluation_code']={name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                   for name in ('eval.py','metrics.py','trust.py','env.py')}
        if policies.config.version==2:
            from trust import paired
            from trust import summarize_samples, distance_standardized
            samples = []
            for offset in range(0,args.episodes,args.batch_size):
                config = replace(policies.config,channel_mode=channel_mode,
                                 seed=args.seed+offset,batch_size=min(args.batch_size,args.episodes-offset))
                _,part = paired(policies,config,return_samples=True)
                part[:,0] += offset
                samples.append(part)
            paired_samples = np.concatenate(samples)
            report["paired"] = summarize_samples(paired_samples,args.episodes,policies.config.symbols)
            report["hunger_distance_adjusted"] = distance_standardized(
                paired_samples,policies.config.symbols,args.episodes)
        write_report(report, directory)
        if policies.config.version==2:
            columns=['episode','valid','kind','hunger_group','symbol','distance_squared']
            columns += [f'{variant}_{outcome}' for variant in ('deleted','swapped','original')
                        for outcome in ('approach','distance3','capture10','target_food15')]
            columns += ['other_packets','predator_visible']
            np.savez_compressed(directory/"paired_samples.npz",samples=paired_samples,columns=columns)
        result.update({
            "checkpoint_world_steps": report["checkpoint_world_steps"],
            "episodes_per_mode": report["episodes_per_mode"],
            "channel_mode": channel_mode,
            "metrics": str(directory / "metrics.json"),
            "task_by_mode": {mode: values["task"] for mode, values in report["modes"].items()},
            "comparisons": report["comparisons"],
        })
    print(f"Report: {directory / 'metrics.json'}")


if __name__ == "__main__":
    main()
