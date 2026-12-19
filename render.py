"""Render one checkpoint episode as a GIF or an MP4 video."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch

from env import BatchedPredatorPreyEnv
from eval import EvaluationChannel, INTERVENTIONS, Policies
from history import track_run


SYMBOL_COLORS = (
    "#1e293b", "#facc15", "#38bdf8", "#c084fc", "#fb7185", "#86efac", "#fdba74", "#cbd5e1",
)


def draw_board(positions, food, symbols, grid, step, catches, eaten, channel, intervention):
    cell = 32
    margin = 16
    top = 62
    size = cell * grid
    image = Image.new("RGB", (size + 2 * margin, size + top + 38), "#101b20")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=19)
    normal = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=11)
    draw.text((margin, 10), "Predator / Prey", font=title, fill="#f8fafc")
    draw.text((margin, 35), f"{channel.upper()}  /  {intervention.upper()}",
              font=normal, fill="#9ec5bd")
    draw.text((size + margin, 35), f"STEP {step:03d}", anchor="ra", font=normal, fill="#d4e6e1")
    for y in range(grid):
        for x in range(grid):
            left, up = margin + x * cell, top + y * cell
            fill = "#24433b" if (x + y) % 2 == 0 else "#294940"
            draw.rectangle((left, up, left + cell - 1, up + cell - 1), fill=fill)
    for x, y in food:
        px, py = margin + x * cell + cell // 2, top + y * cell + cell // 2
        draw.polygon(((px, py - 7), (px + 7, py), (px, py + 7), (px - 7, py)),
                     fill="#a3e635", outline="#305021")

    occupants = defaultdict(list)
    for index, (x, y, is_prey) in enumerate(positions):
        occupants[x, y].append((is_prey, symbols[index]))
    for (x, y), agents in occupants.items():
        count = len(agents)
        cols = min(count, 3)
        rows = (count + cols - 1) // cols
        for index, (is_prey, symbol) in enumerate(agents):
            px = margin + x * cell + (2 * (index % cols) + 1) * cell / (2 * cols)
            py = top + y * cell + (2 * (index // cols) + 1) * cell / (2 * rows)
            radius = 9 if count == 1 else 4
            if is_prey:
                draw.ellipse((px - radius, py - radius, px + radius, py + radius),
                             fill="#d8efff", outline="#17446e", width=2)
            else:
                draw.polygon(((px, py - radius), (px + radius, py + radius),
                              (px - radius, py + radius)), fill="#fb7859", outline="#632613")
            if symbol:
                bx, by = px + radius - 1, py - radius + 1
                draw.ellipse((bx - 5, by - 6, bx + 5, by + 5), fill=SYMBOL_COLORS[symbol],
                             outline="#0c1117")
                draw.text((bx, by), str(symbol), anchor="mm", font=small, fill="#141923")

    draw.text((margin, top + size + 11), "Prey: circles   Predators: triangles   Food: diamonds",
              font=normal, fill="#c7d7e0")
    draw.text((size + margin, top + size + 11), f"Caught {catches}  Food {eaten}",
              anchor="ra", font=normal, fill="#f8fafc")
    return image


def episode_frames(policies, config, mode, steps, stride):
    torch.manual_seed(config.seed)
    env = BatchedPredatorPreyEnv(config, trace_messages=mode == "shuffled")
    obs = env.reset(seed=config.seed)
    policies.reset_memory(1)
    intervention = EvaluationChannel(mode, 1, env.positions.device, config.seed)
    last_sent = torch.zeros((1, config.n_agents), dtype=torch.long, device=env.device)
    catches, eaten = 0, 0
    for tick in range(steps):
        view = intervention.apply(obs, env.message_senders, last_sent)
        move, msg = policies.act(view)
        if tick % stride == 0 or tick == steps - 1:
            positions = [
                (x, y, index < config.n_prey)
                for index, (x, y) in enumerate(env.positions[0].tolist())
            ]
            food = [
                (cell % config.grid_size, cell // config.grid_size)
                for cell, alive in zip(env.food_cells[0].flatten().tolist(),
                                       env.food_alive[0].flatten().tolist())
                if alive
            ]
            yield draw_board(positions, food, msg[0].tolist(), config.grid_size,
                             tick + 1, catches, eaten, config.channel_mode, mode)
        env.mute_delivery = mode == "muted"
        obs, _, _, info = env.step(move, msg)
        policies.clear_memory(info.rnn_reset)
        catches += info.caught.sum().item()
        eaten += info.food_eaten.sum().item()
        last_sent = msg


def write_video(path: Path, frames, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".gif":
        first, *rest = frames
        first.save(path, save_all=True, append_images=rest, duration=round(1000 / fps), loop=0)
        return

    from imageio_ffmpeg import write_frames

    first = next(frames)
    width, height = first.size
    writer = write_frames(str(path), (width, height), fps=fps, codec="libx264",
                          pix_fmt_out="yuv420p", macro_block_size=2)
    writer.send(None)
    try:
        writer.send(first.tobytes())
        for image in frames:
            writer.send(image.tobytes())
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--channel-mode", choices=("open", "closed"))
    parser.add_argument("--intervention", choices=INTERVENTIONS, default="normal")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()
    if args.output.suffix.lower() not in (".gif", ".mp4") or args.output.exists():
        parser.error("Output must be a new .gif or .mp4 file")
    if args.stride < 1 or not 1 <= args.fps <= 60 or (args.steps is not None and args.steps < 1):
        parser.error("Use positive steps and stride, and fps between 1 and 60")
    if args.device=="cpu":
        torch.set_num_threads(1)
    with track_run("render", args.output, {
        "checkpoint": str(args.checkpoint), "device": args.device,
        "seed": args.seed, "intervention": args.intervention,
        "channel_mode_override": args.channel_mode,
        "requested_steps": args.steps, "fps": args.fps, "stride": args.stride,
    }) as result:
        policies = Policies(args.checkpoint, args.device)
        config = replace(policies.config, batch_size=1, seed=args.seed,
                         channel_mode=args.channel_mode or policies.config.channel_mode)
        steps = min(args.steps or config.max_steps, config.max_steps)
        write_video(args.output, episode_frames(policies, config, args.intervention, steps, args.stride), args.fps)
        result.update(steps=steps, bytes=args.output.stat().st_size)
    print(f"Rendered {steps} episode steps to {args.output}")


if __name__ == "__main__":
    main()
