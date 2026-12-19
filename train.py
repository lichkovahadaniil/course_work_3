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
from env import stage_actions, BatchedPredatorPreyEnv, Observation
from models import PredatorNet, PreyNet
from history import track_run
from ppo import IPPO, RolloutBuffer, sample_action


CODE_SNAPSHOT = {
    name:Path(__file__).with_name(name).read_bytes()
    for name in ('config.py','env.py','models.py','ppo.py','train.py','experiment.py','hardware.py')
}


def save_checkpoint(
    path: Path, updates: int, world_steps: int, env_config: EnvConfig,
    ppo_config: PPOConfig, trainers: tuple[IPPO, IPPO], runtime=None,
) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save({
        "format_version": env_config.version, "runtime": runtime,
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
    stats = torch.zeros(9, device=env.device)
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

        move, msg = stage_actions(env.config, observation, torch.cat(moves,1), torch.cat(messages,1))
        observation, rewards, _, info = env.step(move,msg)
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
            (msg[:,:sizes[0]] != 0).float().mean(), (msg[:,sizes[0]:] != 0).float().mean(),
            *((info.starved[:,:sizes[0]].sum()/env.config.batch_size,
               info.starved[:,sizes[0]:].sum()/env.config.batch_size,
               info.helped.sum()/env.config.batch_size) if info.starved is not None else (stats.new_zeros(()),)*3),
        ))

    last_values = []
    for trainer, obs, memory in zip(trainers, (observation.prey, observation.predator), hidden):
        with trainer.autocast():
            last_values.append(trainer.model(obs, memory)[2])
    names = (
        "prey_reward", "predator_reward", "catches_per_world_step", "food_per_world_step",
        "prey_active_msg_rate", "predator_active_msg_rate", "prey_starved", "wolf_starved", "help",
    )
    metrics = dict(zip(names, (stats / steps).tolist()))
    c=env.config
    prey_deaths=(metrics['catches_per_world_step']+metrics['prey_starved'])/c.n_prey
    metrics.update(
        prey_food_component=metrics['food_per_world_step']*c.prey_food_reward/c.n_prey,
        prey_help_component=metrics['help']*c.help_reward/c.n_prey,
        prey_capture_component=metrics['catches_per_world_step']*c.prey_caught_penalty/c.n_prey,
        prey_starvation_component=metrics['prey_starved']*c.starvation/c.n_prey,
        prey_survival_component=(1-prey_deaths)*c.prey_alive_reward,
        prey_signal_component=-metrics['prey_active_msg_rate']*c.c_signal,
        predator_capture_component=metrics['catches_per_world_step']*c.predator_catch_reward/c.n_pred,
        predator_starvation_component=metrics['wolf_starved']*c.starvation/c.n_pred,
        predator_step_component=c.predator_step_reward,
        predator_signal_component=-metrics['predator_active_msg_rate']*c.c_signal,
    )
    return observation, hidden, reset, last_values, metrics


def train(
    env_config: EnvConfig, ppo_config: PPOConfig, run_dir: Path,
    total_steps: int, max_seconds: float | None, checkpoint_every: int, amp: bool = False, source=None, resume=False,
) -> None:
    with track_run("train", run_dir, {
        "environment": asdict(env_config), "ppo": asdict(ppo_config),
        "total_steps": total_steps, "max_seconds": max_seconds, "amp": amp, "source": str(source), "resume": resume,
    }) as result:
        result.update(_train(env_config, ppo_config, run_dir, total_steps, max_seconds, checkpoint_every, amp, source, resume))


def _train(
    env_config: EnvConfig, ppo_config: PPOConfig, run_dir: Path,
    total_steps: int, max_seconds: float | None, checkpoint_every: int, amp: bool = False, source=None, resume=False,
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
        IPPO(PreyNet(env_config.prey_vision, ppo_config.use_attention, env_config).to(env.device), ppo_config, amp),
        IPPO(PredatorNet(env_config.pred_vision, ppo_config.use_attention, env_config).to(env.device), ppo_config, amp),
    )
    sizes = (env_config.n_prey, env_config.n_pred)
    hidden = tuple(trainer.model.initial_hidden(batch, n) for trainer, n in zip(trainers, sizes))
    reset = tuple(torch.ones((batch, n), device=env.device, dtype=torch.bool) for n in sizes)
    buffers = (
        RolloutBuffer(observation.prey, hidden[0], ppo_config),
        RolloutBuffer(observation.predator, hidden[1], ppo_config),
    )
    world_steps, updates = 0, 0
    if source:
        saved = torch.load(source,map_location=env.device,weights_only=True)
        for kind,trainer in zip(("prey","predator"),trainers):
            trainer.model.load_state_dict(saved[kind+"_model"])
            if resume:
                trainer.optimizer.load_state_dict(saved[kind+"_optimizer"])
        if resume:
            if (asdict(EnvConfig(**saved["env_config"]))!=asdict(env_config)
                    or asdict(PPOConfig(**saved["ppo_config"]))!=asdict(ppo_config)
                    or saved["amp"]!=amp or not saved.get("runtime")):
                raise ValueError("Resume needs identical parameters and a runtime snapshot")
            state = saved["runtime"]
            vars(env).update(state["world"])
            env.generator.set_state(state["generator"].cpu())
            torch.set_rng_state(state["cpu"].cpu())
            if env.device.type=="cuda":
                torch.cuda.set_rng_state(state["cuda"].cpu())
            hidden,reset = state["hidden"],state["reset"]
            observation = env._observe(state["origin"],env._prev_msg)
            world_steps,updates = saved["world_steps"],saved["updates"]
            if total_steps<=world_steps:
                raise ValueError("Increase step budget to continue")
        del saved
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=False)
    save_checkpoint(checkpoints / "initial.pt", updates, world_steps, env_config, ppo_config, trainers)
    if env.device.type == "cuda":
        torch.cuda.synchronize(env.device)

    print(f"device={env.positions.device} seed={env_config.seed} logs={run_dir}", flush=True)
    start = perf_counter()
    start_steps = world_steps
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
                if ((kind=="predator" and env_config.stage=="chase")
                        or (kind=="prey" and env_config.stage in ("listen","lure"))):
                    update_metrics[kind+"_loss"] = update_metrics[kind+"_value_loss"] = 0.
                    continue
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
            if env.device.type=='cuda':
                from hardware import gpu_memory_mib
                free,total=torch.cuda.mem_get_info(env.device)
                usage=gpu_memory_mib(env.device.index or 0)
                desktop_used=usage[0] if usage else (total-free)/1024**2
                if desktop_used>6.5*1024:
                    # Sequence minibatches are dead here. Release cached blocks
                    # when other desktop applications consume the VRAM budget.
                    torch.cuda.empty_cache()
                    free,total=torch.cuda.mem_get_info(env.device)
                    usage=gpu_memory_mib(env.device.index or 0)
                row['desktop_used_cuda_mib']=usage[0] if usage else (total-free)/1024**2
                row['device_used_cuda_mib']=(total-free)/1024**2
            if not all(math.isfinite(value) for value in row.values()):
                raise FloatingPointError(f"Non-finite training metrics at update {updates}: {row}")
            progress=run_dir/'progress.tmp'
            import json,os
            progress.write_text(json.dumps(dict(pid=os.getpid(),state='running',budget=total_steps,**row),allow_nan=False),encoding='utf8')
            progress.replace(run_dir/'progress.json')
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
            import time
            while (run_dir/"pause").exists() and not (run_dir/"stop").exists():
                time.sleep(.3)
            stopped = (run_dir/"stop").exists()
            if stopped or updates % checkpoint_every == 0 or timed_out or world_steps >= total_steps:
                runtime = None
                if env_config.version==2:
                    keys = ("positions","food_cells","food_alive","age","health","wolf_age",
                            "just_born","ttl","owner","paid","elapsed_steps","_prev_move","_prev_msg",
                            "food_generation")
                    runtime = dict(world={k:getattr(env,k) for k in keys}, origin=env.origin,
                                   generator=env.generator.get_state(),hidden=hidden,reset=reset,
                                   cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if env.device.type=="cuda" else None)
                save_checkpoint(
                    checkpoints / "latest.pt", updates, world_steps, env_config, ppo_config, trainers,runtime
                )
            if stopped or timed_out:
                break
    names = ("prey_reward", "predator_reward", "prey_loss", "predator_loss",
             "prey_value_loss", "predator_value_loss", "food_per_world_step", "catches_per_world_step")
    progress.write_text(json.dumps(dict(pid=os.getpid(),state='completed' if world_steps>=total_steps else 'stopped',
                                        budget=total_steps,**row),allow_nan=False),encoding='utf8')
    progress.replace(run_dir/'progress.json')
    return {
        "updates": updates, "world_steps": world_steps,
        "elapsed_seconds": elapsed, "world_steps_per_second": (world_steps-start_steps) / elapsed,
        "peak_allocated_cuda_mib": peak_vram_mib,
        "stop_reason": "user" if stopped else "time_limit" if timed_out else "step_budget",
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
