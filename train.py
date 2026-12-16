"""Train both species together and log one CSV row per rollout/update."""

import argparse
import csv
from collections import deque
from dataclasses import asdict
import math
from pathlib import Path
from time import perf_counter
from statistics import fmean

import torch
from torch import Tensor

from config import EnvConfig, PPOConfig
from env import BatchedPredatorPreyEnv, Observation
from models import PredatorNet, PreyNet
from history import track_run
from ppo import IPPO, RolloutBuffer, sample_action


def save_checkpoint(
    path: Path, updates: int, world_steps: int, env_config: EnvConfig,
    ppo_config: PPOConfig, trainers: tuple[IPPO, IPPO],
) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save({
        "format_version": 1,
        "updates": updates,
        "world_steps": world_steps,
        "env_config": asdict(env_config),
        "ppo_config": asdict(ppo_config),
        "amp": trainers[0].amp,
        "prey_model": trainers[0].model.state_dict(),
        "predator_model": trainers[1].model.state_dict(),
        "prey_optimizer": trainers[0].optimizer.state_dict(),
        "predator_optimizer": trainers[1].optimizer.state_dict(),
    }, temporary)
    temporary.replace(path)


@torch.no_grad()
def collect_rollout(
    env: BatchedPredatorPreyEnv, trainers: tuple[IPPO, IPPO], buffers: tuple[RolloutBuffer, RolloutBuffer],
    observation: Observation, hidden: tuple[Tensor, Tensor], reset: tuple[Tensor, Tensor],
) -> tuple:
    steps = trainers[0].config.rollout_steps
    stats = torch.zeros(6, device=env.device)
    sizes = (env.config.n_prey, env.config.n_pred)
    for tick in range(steps):
        inputs = (observation.prey, observation.predator)
        moves, messages, log_probs, values, next_hidden = [], [], [], [], []
        for trainer, obs, memory in zip(trainers, inputs, hidden):
            with trainer.autocast():
                move_logits, msg_logits, value, memory_after = trainer.model(obs, memory)
            move, move_log_prob = sample_action(move_logits)
            msg, msg_log_prob = sample_action(msg_logits)
            moves.append(move)
            messages.append(msg)
            log_probs.append(move_log_prob + msg_log_prob)
            values.append(value)
            next_hidden.append(memory_after)

        observation, rewards, _, info = env.step(
            torch.cat(moves, dim=1), torch.cat(messages, dim=1)
        )
        # A prey life ends on capture. Both species terminate at an episode reset.
        next_reset = info.rnn_reset.split(sizes, dim=1)
        split_rewards = rewards.split(sizes, dim=1)
        for index, buffer in enumerate(buffers):
            buffer.write(
                tick, inputs[index], hidden[index], reset[index], moves[index], messages[index],
                log_probs[index], values[index], split_rewards[index], next_reset[index],
            )
        hidden = tuple(
            memory.masked_fill(clear[..., None], 0.0)
            for memory, clear in zip(next_hidden, next_reset)
        )
        reset = next_reset
        stats += torch.stack((
            split_rewards[0].mean(), split_rewards[1].mean(),
            info.caught.sum(dim=1).float().mean(),
            info.food_eaten.sum(dim=1).float().mean(),
            (messages[0] != 0).float().mean(), (messages[1] != 0).float().mean(),
        ))

    last_values = []
    for trainer, obs, memory in zip(trainers, (observation.prey, observation.predator), hidden):
        with trainer.autocast():
            last_values.append(trainer.model(obs, memory)[2])
    names = (
        "prey_reward", "predator_reward", "catches_per_world_step", "food_per_world_step",
        "prey_active_msg_rate", "predator_active_msg_rate",
    )
    metrics = dict(zip(names, (stats / steps).tolist()))
    return observation, hidden, reset, last_values, metrics


def train(
    env_config: EnvConfig, ppo_config: PPOConfig, run_dir: Path,
    total_steps: int, max_seconds: float | None, checkpoint_every: int, amp: bool = False,
) -> None:
    with track_run("train", run_dir, {
        "environment": asdict(env_config), "ppo": asdict(ppo_config),
        "total_steps": total_steps, "max_seconds": max_seconds, "amp": amp,
    }) as result:
        result.update(_train(env_config, ppo_config, run_dir, total_steps, max_seconds, checkpoint_every, amp))


def _train(
    env_config: EnvConfig, ppo_config: PPOConfig, run_dir: Path,
    total_steps: int, max_seconds: float | None, checkpoint_every: int, amp: bool = False,
) -> dict:
    torch.manual_seed(env_config.seed)
    if torch.device(env_config.device).type == "cuda":
        torch.set_float32_matmul_precision("high")
    if amp:
        device = torch.device(env_config.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("--amp requires a CUDA device with native BF16")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("--amp requires a CUDA device with native BF16")
    env = BatchedPredatorPreyEnv(env_config)
    observation = env.reset(seed=env_config.seed)
    batch = env_config.batch_size
    trainers = (
        IPPO(PreyNet(env_config.prey_vision, ppo_config.use_attention).to(env.device), ppo_config, amp),
        IPPO(PredatorNet(env_config.pred_vision, ppo_config.use_attention).to(env.device), ppo_config, amp),
    )
    sizes = (env_config.n_prey, env_config.n_pred)
    hidden = tuple(trainer.model.initial_hidden(batch, n) for trainer, n in zip(trainers, sizes))
    reset = tuple(torch.ones((batch, n), device=env.device, dtype=torch.bool) for n in sizes)
    buffers = (
        RolloutBuffer(observation.prey, hidden[0], ppo_config),
        RolloutBuffer(observation.predator, hidden[1], ppo_config),
    )
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=False)
    save_checkpoint(checkpoints / "initial.pt", 0, 0, env_config, ppo_config, trainers)
    if env.device.type == "cuda":
        torch.cuda.synchronize(env.device)

    print(f"device={env.positions.device} seed={env_config.seed} logs={run_dir}", flush=True)
    start = perf_counter()
    world_steps, updates = 0, 0
    first_rows = []
    last_rows = deque(maxlen=10)
    with (run_dir / "training.csv").open("x", newline="", encoding="utf-8") as log:
        writer = None
        peak_vram_mib = 0.0
        while world_steps < total_steps:
            update_start = perf_counter()
            observation, hidden, reset, last_values, metrics = collect_rollout(
                env, trainers, buffers, observation, hidden, reset
            )
            update_metrics = {}
            for kind, trainer, buffer, value in zip(
                ("prey", "predator"), trainers, buffers, last_values
            ):
                update_metrics.update(
                    {f"{kind}_{key}": val for key, val in trainer.update(buffer, value).items()}
                )
            updates += 1
            world_steps += batch * ppo_config.rollout_steps
            elapsed = perf_counter() - start
            if env.device.type == "cuda":
                peak_vram_mib = torch.cuda.max_memory_allocated(env.device) / 1024**2
            row = {
                "update": updates, "world_steps": world_steps, "elapsed_seconds": elapsed,
                "world_steps_per_second": batch * ppo_config.rollout_steps / (perf_counter() - update_start),
                "peak_allocated_cuda_mib": peak_vram_mib, **metrics, **update_metrics,
            }
            if not all(math.isfinite(value) for value in row.values()):
                raise FloatingPointError(f"Non-finite training metrics at update {updates}: {row}")
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if len(first_rows) < 10:
                first_rows.append(row)
            last_rows.append(row)
            log.flush()
            print(
                f"update={updates:03d} worlds={world_steps:>8,d} time={elapsed:6.1f}s "
                f"reward(prey/pred)={row['prey_reward']:+.4f}/{row['predator_reward']:+.4f} "
                f"loss={row['prey_loss']:+.3f}/{row['predator_loss']:+.3f}",
                flush=True,
            )
            timed_out = max_seconds is not None and elapsed >= max_seconds
            if updates % checkpoint_every == 0 or timed_out or world_steps >= total_steps:
                save_checkpoint(
                    checkpoints / "latest.pt", updates, world_steps, env_config, ppo_config, trainers
                )
            if timed_out:
                break
    names = ("prey_reward", "predator_reward", "prey_loss", "predator_loss",
             "prey_value_loss", "predator_value_loss", "food_per_world_step", "catches_per_world_step")
    return {
        "updates": updates, "world_steps": world_steps,
        "elapsed_seconds": elapsed, "world_steps_per_second": world_steps / elapsed,
        "peak_allocated_cuda_mib": peak_vram_mib,
        "stop_reason": "time_limit" if timed_out else "step_budget",
        "checkpoint": str(checkpoints / "latest.pt"), "csv": str(run_dir / "training.csv"),
        "first_window_count": len(first_rows), "last_window_count": len(last_rows),
        "first_window": {key: fmean(row[key] for row in first_rows) for key in names},
        "last_window": {key: fmean(row[key] for row in last_rows) for key in names},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--channel-mode", choices=("open", "closed"), default="open")
    parser.add_argument("--c-signal", type=float, default=0.0)
    parser.add_argument("--use-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--minibatches", type=int, default=PPOConfig().minibatches,
                        help="number of minibatches per species per PPO epoch")
    parser.add_argument("--amp", "--bf16", action="store_true", help="enable CUDA BF16 autocast")
    parser.add_argument("--total-steps", type=int, default=5_000_000,
                        help="minimum number of steps across all worlds, rounded to a full rollout")
    parser.add_argument("--max-seconds", type=float,
                        help="stop after the first completed update at or above this elapsed time")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/ippo_seed0"))
    args = parser.parse_args()
    if args.total_steps < 1 or args.checkpoint_every < 1:
        parser.error("total steps and checkpoint interval must be positive")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error("max seconds must be positive and finite")
    env_config = EnvConfig(
        seed=args.seed, device=args.device, batch_size=args.batch_size,
        channel_mode=args.channel_mode, c_signal=args.c_signal,
    )
    if args.minibatches < 1:
        parser.error("--minibatches must be positive")
    ppo_config = PPOConfig(use_attention=args.use_attention, minibatches=args.minibatches)
    chunks = ppo_config.rollout_steps // ppo_config.sequence_length
    if args.minibatches > chunks * args.batch_size * min(env_config.n_pred, env_config.n_prey):
        parser.error("--minibatches exceeds the number of sequences per species")
    train(env_config, ppo_config, args.run_dir, args.total_steps, args.max_seconds,
          args.checkpoint_every, args.amp)


if __name__ == "__main__":
    main()
