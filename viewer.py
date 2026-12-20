"""Watch a single episode in a standalone Pygame window."""

import argparse
from collections import defaultdict
from dataclasses import replace
from enum import Enum, auto
from pathlib import Path
import pickle

import pygame as pg
import torch

from config import research, EnvConfig, MESSAGE_COUNT, MOVE_COUNT
from env import BatchedPredatorPreyEnv
from eval import EvaluationChannel, INTERVENTIONS, Policies
from history import record_event


ROOT = Path(__file__).resolve().parent
FIELD = 600
WIDTH = FIELD + 260
HEIGHT = 600
MENU_MODES = ("open", "closed", "muted", "shuffled")
MENU_ROWS = tuple(pg.Rect(192, y, 476, height) for y, height in (
    (203, 40), (272, 40), (341, 40), (408, 44), (467, 44),
))
NAME_FIELD = 2
MAX_NAME_LENGTH = 64
INK = "#111c15"
PANEL = "#19291e"
BORDER = "#4c7256"
TEXT = "#f3edce"
SUBTLE = "#afc5a1"
GOLD = "#ffcb66"
SIGNALS = ("#111c15", "#ffca67", "#6ed5fa", "#dc97fa", "#fb8ca3", "#96e689", "#ffa076", "#c0acf5")

# Each character occupies one pixel before nearest-neighbor scaling.
SPRITES = {
    "wolf": (
        (
            ".d....d.", ".gd..dg.", ".gddddg.", "dgGGGGgd",
            "dGrGGrGd", ".gGGGGg.", "..gddg..", "...dd...",
        ),
        {"d": "#343741", "g": "#676a72", "G": "#a0a29c", "r": "#ff4655"},
    ),
    "hare": (
        (
            ".w...w..", ".wp.wpw.", ".wp.wpw.", "..www...",
            ".wHWHw..", "wWHHWHw.", ".wwpww..", "..www...",
        ),
        {"w": "#dfd2b5", "W": "#fff5d8", "H": "#322c28", "p": "#f1a5a4"},
    ),
    "food": (
        (
            "....g.g.", "....GG..", ".....Gg.", "...oo...",
            "..oOOo..", "..oOo...", ".oOo....", ".oo.....",
        ),
        {"g": "#3d913e", "G": "#a5c64a", "o": "#de6734", "O": "#ffae47"},
    ),
}


class Screen(Enum):
    MENU = auto()
    RUNNING = auto()
    PAUSED = auto()


def discover_checkpoints() -> list[Path | None]:
    paths = set((ROOT / "checkpoints").rglob("*.pt"))
    paths.update(ROOT.glob("runs/*/checkpoints/*.pt"))
    paths.update(ROOT.glob("archives/*/runs/*/checkpoints/*.pt"))
    # Symbolic checkpoints have their own two-agent viewer and file format.
    paths={p for p in paths if not p.parent.parent.name.startswith('symbolic_')}
    return [None, *sorted(path for path in paths if path.is_file() and path.resolve().is_relative_to(ROOT))]


def checkpoint_label(path: Path | None) -> str:
    if path is None:
        return "RANDOM AGENTS"
    if path.is_relative_to(ROOT / "runs"):
        return f"{path.parent.parent.name} / {path.stem}"
    if path.is_relative_to(ROOT / 'archives'):
        return f"ARCHIVE / {path.parent.parent.name} / {path.stem}"
    return str(path.relative_to(ROOT / "checkpoints"))


class Simulation:
    def __init__(
        self, checkpoint: Path | None, mode: str, device: str, seed: int, name: str = "",
    ) -> None:
        torch.manual_seed(seed)
        self.policies = Policies(checkpoint, device) if checkpoint else None
        base = self.policies.config if self.policies else research(device=device,stage="joint")
        routing = mode if mode in ("open", "closed") else base.channel_mode
        self.config = replace(base, batch_size=1, seed=seed, channel_mode=routing)
        self.env = BatchedPredatorPreyEnv(self.config, trace_messages=True)
        self.device = self.env.positions.device
        intervention = mode if mode in ("muted", "shuffled") else "normal"
        self.channel = EvaluationChannel(intervention, 1, self.device, seed)
        self.act_rng = torch.Generator(device=self.device)
        self.checkpoint = checkpoint
        self.name = name.strip() or f'{checkpoint_label(checkpoint)} · {mode.upper()}'
        self.episode = 0
        self.restart()
        self.session_id = record_event("viewer", "started", path=checkpoint, details={
            "name": self.name, "device": device, "seed": seed, "channel": self.channel_label,
        })

    def _begin_episode(self) -> None:
        self.episode += 1
        self.selected = self.helped = self.starved = self.wolf_dead = 0
        self.step = self.catches = self.eaten = 0
        self.last_sent = torch.zeros((1, self.config.n_agents), dtype=torch.long, device=self.device)
        self.counts = torch.zeros((2, MESSAGE_COUNT), dtype=torch.long, device=self.device)
        self.channel.history.zero_()
        self.finished = False
        self.channel_history = [{"after_step": 0, "channel": self.channel_label}]
        self.positions = self.env.positions
        self.food = self.env.food_cells
        self.food_alive = self.env.food_alive
        self.emitters = self.positions
        self.last_symbols = self.last_sent

    def restart(self) -> None:
        seed = self.config.seed
        torch.manual_seed(seed)
        self.act_rng.manual_seed(seed)
        self.observation = self.env.reset(seed)
        if self.policies:
            self.policies.reset_memory(1)
        self.channel = EvaluationChannel(self.channel.mode, 1, self.device, seed)
        self._begin_episode()

    @property
    def channel_label(self) -> str:
        routing = self.config.channel_mode.upper()
        return routing if self.channel.mode == "normal" else f"{self.channel.mode.upper()} / {routing}"

    def next_channel(self) -> None:
        self.channel.mode = INTERVENTIONS[(INTERVENTIONS.index(self.channel.mode) + 1) % len(INTERVENTIONS)]
        if not self.finished:
            self.channel_history.append({"after_step": self.step, "channel": self.channel_label})

    @torch.no_grad()
    def advance(self) -> None:
        if self.finished:
            self._begin_episode()
        obs = self.channel.apply(self.observation, self.env.message_senders, self.last_sent)
        if self.channel.mode != "shuffled":
            self.channel.remember(self.last_sent)
        if self.policies:
            move, msg = self.policies.act(obs)
        else:
            move = torch.randint(MOVE_COUNT, self.last_sent.shape, device=self.device, generator=self.act_rng)
            msg = torch.randint(self.config.symbols, self.last_sent.shape, device=self.device, generator=self.act_rng)

        self.emitters = self.env.positions
        self.step += 1
        self.finished = self.step == self.config.max_steps
        # The environment auto-resets at the horizon. Keep the final display
        # on the last pre-move board until the next simulation tick.
        self.env.mute_delivery = self.channel.mode == "muted"
        self.observation, _, _, info = self.env.step(move, msg)
        if not self.finished:
            self.positions = self.env.positions
            self.food = self.env.food_cells
            self.food_alive = self.env.food_alive
        if self.policies:
            self.policies.clear_memory(info.rnn_reset)
        totals = torch.stack((
            info.caught.sum(), info.food_eaten.sum(),
        )).tolist()
        if info.starved is not None:
            self.starved += int(info.starved[:,:self.config.n_prey].sum())
            self.wolf_dead += int(info.starved[:,self.config.n_prey:].sum())
            self.helped += int(info.helped.sum())
        self.catches += totals[0]
        self.eaten += totals[1]
        indices = torch.arange(MESSAGE_COUNT, device=self.device)
        messages = msg[0, :, None] == indices
        prey, wolves = messages.split((self.config.n_prey, self.config.n_pred))
        self.counts += torch.stack((prey.sum(dim=0), wolves.sum(dim=0)))
        self.last_symbols = msg
        self.last_sent = msg
        if self.finished:
            self.record_episode("completed", "horizon")

    def record_episode(self, status: str, reason: str) -> None:
        record_event("viewer_episode", status, path=self.checkpoint, run_id=self.session_id, details={
            "name": self.name, "episode": self.episode, "reason": reason, "steps": self.step,
            "catches": self.catches, "food_eaten": self.eaten, "channel": self.channel_label,
            "channel_history": self.channel_history,
            "wolf_symbol_counts": self.counts[1, 1:].tolist(),
            "hare_symbol_counts": self.counts[0, 1:].tolist(),
        })

    def close(self, reason: str) -> None:
        if self.step and not self.finished:
            self.record_episode("partial", reason)
        record_event("viewer", "completed", path=self.checkpoint, run_id=self.session_id,
                     details={"name": self.name, "reason": reason})


def pixel_sprite(name: str) -> pg.Surface:
    rows, colors = SPRITES[name]
    sprite = pg.Surface((8, 8), pg.SRCALPHA)
    for y, row in enumerate(rows):
        for x, color in enumerate(row):
            if color != ".":
                sprite.set_at((x, y), colors[color])
    return sprite


def grass_board(grid: int) -> pg.Surface:
    board = pg.Surface((FIELD, FIELD))
    for y in range(grid):
        for x in range(grid):
            left, right = x * FIELD // grid, (x + 1) * FIELD // grid
            top, bottom = y * FIELD // grid, (y + 1) * FIELD // grid
            color = ("#203c26", "#25432c", "#24412a")[(x * 13 + y * 7) % 3]
            pg.draw.rect(board, color, (left, top, right - left, bottom - top))
            pg.draw.line(board, "#1b3322", (left, top), (right - 1, top))
            pg.draw.line(board, "#1b3322", (left, top), (left, bottom - 1))
            for offset in (0, 1, 2):
                xx = left + ((x * 17 + y * 11 + offset * 13) % 31 + 3) * (right - left) // 40
                yy = top + ((x * 7 + y * 19 + offset * 9) % 31 + 3) * (bottom - top) // 40
                pg.draw.rect(board, "#315235", (xx, yy, 2, 2))
    return board


class Viewer:
    def __init__(self, window: pg.Surface, device: str, seed: int) -> None:
        self.window = window
        self.device = device
        self.seed = seed
        self.state = Screen.MENU
        self.running = True
        self.checkpoints = discover_checkpoints()
        self.checkpoint_index = self.mode_index = self.focus = 0
        self.simulation_name = ""
        self.error = ""
        self.sim: Simulation | None = None
        self.rate = 8
        self.accumulator = 0.0
        self.show_ranges = False
        self.fonts = {
            size: pg.font.SysFont(("consolas", "couriernew", "monospace"), size)
            for size in (12, 14, 16, 18, 20, 26, 38)
        }
        self.sprite_pixels = {name: pixel_sprite(name) for name in SPRITES}
        self.scaled_sprites = {}
        self.board = grass_board(15)
        self.overlay = pg.Surface((FIELD, FIELD), pg.SRCALPHA)
        self.background = self._menu_background()
        pg.key.stop_text_input()

    def _menu_background(self) -> pg.Surface:
        surface = pg.Surface((WIDTH, HEIGHT))
        surface.fill(INK)
        for y in range(0, HEIGHT, 28):
            for x in range(0, WIDTH, 28):
                pg.draw.rect(surface, ("#182a1e", "#1b2e21")[(x // 28 + y // 28) % 2], (x, y, 27, 27))
        return surface

    def text(self, value, size, point, color=TEXT, anchor="topleft"):
        surface = self.fonts[size].render(str(value), False, color)
        self.window.blit(surface, surface.get_rect(**{anchor: point}))

    def start(self) -> None:
        try:
            self.sim = Simulation(
                self.checkpoints[self.checkpoint_index], MENU_MODES[self.mode_index],
                self.device, self.seed, self.simulation_name,
            )
        except (OSError, ValueError, RuntimeError, EOFError, LookupError, TypeError, pickle.UnpicklingError) as error:
            self.error = f"Could not start: {str(error).splitlines()[0]}"[:68]
            return
        self.error = ""
        self.accumulator = 0.0
        self.board = grass_board(self.sim.config.grid_size)
        pg.key.stop_text_input()
        self.state = Screen.RUNNING

    def select(self, focus: int, direction: int) -> None:
        if focus == 0:
            self.checkpoint_index = (self.checkpoint_index + direction) % len(self.checkpoints)
        elif focus == 1:
            self.mode_index = (self.mode_index + direction) % len(MENU_MODES)

    def set_focus(self, row: int) -> None:
        self.focus = row
        if row == NAME_FIELD:
            pg.key.start_text_input()
            pg.key.set_text_input_rect(MENU_ROWS[NAME_FIELD])
        else:
            pg.key.stop_text_input()

    def activate(self, row: int) -> None:
        if row < NAME_FIELD:
            self.select(row, 1)
        elif row == NAME_FIELD:
            self.set_focus(row + 1)
        elif row == NAME_FIELD + 1:
            self.start()
        else:
            self.running = False

    def menu_event(self, event: pg.event.Event) -> None:
        if event.type == pg.TEXTINPUT and self.focus == NAME_FIELD:
            value = "".join(char for char in event.text if char.isprintable())
            self.simulation_name = (self.simulation_name + value)[:MAX_NAME_LENGTH]
        elif event.type == pg.KEYDOWN:
            if event.key in (pg.K_UP, pg.K_DOWN, pg.K_TAB):
                backward = event.key == pg.K_UP or (event.key == pg.K_TAB and event.mod & pg.KMOD_SHIFT)
                self.set_focus((self.focus + (-1 if backward else 1)) % len(MENU_ROWS))
            elif self.focus == NAME_FIELD and event.key == pg.K_BACKSPACE:
                self.simulation_name = self.simulation_name[:-1]
            elif event.key in (pg.K_LEFT, pg.K_RIGHT):
                self.select(self.focus, -1 if event.key == pg.K_LEFT else 1)
            elif event.key in (pg.K_RETURN, pg.K_KP_ENTER) or (
                event.key == pg.K_SPACE and self.focus != NAME_FIELD
            ):
                self.activate(self.focus)
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            for row, rect in enumerate(MENU_ROWS):
                if rect.collidepoint(event.pos):
                    self.set_focus(row)
                    if row < NAME_FIELD:
                        self.select(row, -1 if event.pos[0] < rect.left + 50 else 1)
                    elif row != NAME_FIELD:
                        self.activate(row)
                    break

    def handle(self, event: pg.event.Event) -> None:
        if event.type == pg.QUIT:
            if self.sim:
                self.sim.close("window_closed")
                self.sim = None
            self.running = False
            return
        if self.state is Screen.MENU:
            self.menu_event(event)
            return
        if event.type == pg.MOUSEBUTTONDOWN and self.sim and self.state!=Screen.MENU:
            sim=self.sim
            point=tuple(int(x*sim.config.grid_size/FIELD) for x in event.pos)
            for index,xy in enumerate(sim.positions[0].tolist()):
                if tuple(xy)==point:
                    sim.selected=index
            return
        if event.type != pg.KEYDOWN:
            return
        if event.key == pg.K_ESCAPE:
            self.sim.close("menu")
            self.sim = None
            self.state = Screen.MENU
        elif event.key == pg.K_SPACE:
            self.state = Screen.PAUSED if self.state is Screen.RUNNING else Screen.RUNNING
            self.accumulator = 0.0
        elif event.key == pg.K_RIGHT and self.state is Screen.PAUSED:
            self.sim.advance()
        elif event.key in (pg.K_UP, pg.K_DOWN):
            self.rate = max(2, min(30, self.rate + (1 if event.key == pg.K_UP else -1)))
        elif event.key == pg.K_m:
            self.sim.next_channel()
        elif event.key == pg.K_v:
            self.show_ranges = not self.show_ranges
        elif event.key == pg.K_r:
            if self.sim.step and not self.sim.finished:
                self.sim.record_episode("partial", "restart")
            self.sim.restart()
            self.accumulator = 0.0

    def tick(self, elapsed: float) -> None:
        if self.state is Screen.RUNNING:
            self.accumulator += min(elapsed, 0.25)
            interval = 1 / self.rate
            while self.accumulator >= interval:
                self.sim.advance()
                self.accumulator -= interval

    def draw_menu(self) -> None:
        self.window.blit(self.background, (0, 0))
        pg.draw.rect(self.window, "#101a13", (146, 48, 568, 500))
        pg.draw.rect(self.window, BORDER, (146, 48, 568, 500), 3)
        pg.draw.line(self.window, BORDER, (175, 171), (685, 171), 2)
        self.text("WOLVES & HARES", 38, (430, 90), anchor="midtop")
        self.text("EMCOM 8-BIT", 18, (430, 137), GOLD, "midtop")
        for index, heading in enumerate(("CHECKPOINT", "CHANNEL", "НАЗВАНИЕ СИМУЛЯЦИИ")):
            self.text(heading, 14, (192, MENU_ROWS[index].top - 19), SUBTLE)
        label = checkpoint_label(self.checkpoints[self.checkpoint_index])
        name = self.simulation_name or "Введите название"
        if self.focus == NAME_FIELD:
            name = self.simulation_name + "|"
            while self.fonts[18].size(name)[0] > 438:
                name = name[1:]
        rows = (label, MENU_MODES[self.mode_index].upper(), name, "START SIMULATION", "QUIT")
        cursor = pg.mouse.get_pos()
        for row, (rect, value) in enumerate(zip(MENU_ROWS, rows)):
            focused = row == self.focus or rect.collidepoint(cursor)
            pg.draw.rect(self.window, "#38513a" if focused else PANEL, rect)
            pg.draw.rect(self.window, GOLD if focused else BORDER, rect, 2)
            if row == NAME_FIELD:
                value = self.fit_text(value, 18, 438)
                self.text(value, 18, (rect.left + 15, rect.centery),
                          TEXT if self.simulation_name or focused else SUBTLE, "midleft")
            else:
                self.text(self.fit_text(value, 18, 356), 18, rect.center, TEXT, "center")
            if row < NAME_FIELD:
                self.text("<", 20, (rect.left + 24, rect.centery), GOLD, "center")
                self.text(">", 20, (rect.right - 24, rect.centery), GOLD, "center")
        if self.error:
            self.text(self.error, 14, (430, 393), "#ff9d8d", "center")

    def fit_text(self, value: str, size: int, width: int) -> str:
        font = self.fonts[size]
        if font.size(value)[0] <= width:
            return value
        while font.size(value + "...")[0] > width:
            value = value[:-1]
        return value + "..."

    def _sprite(self, name: str, size: int) -> pg.Surface:
        key = (name, size)
        if key not in self.scaled_sprites:
            self.scaled_sprites[key] = pg.transform.scale(self.sprite_pixels[name], (size, size))
        return self.scaled_sprites[key]

    def draw_game(self, fps: float) -> None:
        sim = self.sim
        cfg = sim.config
        self.window.blit(self.board, (0, 0))
        cell = FIELD / cfg.grid_size
        symbols = sim.last_symbols[0].tolist()
        agents = sim.positions[0].tolist()
        if self.show_ranges:
            self.overlay.fill((0, 0, 0, 0))
            for index, (x, y) in enumerate(agents):
                prey = index < cfg.n_prey
                r = cfg.prey_vision if prey else cfg.pred_vision
                color = (227, 219, 175, 115) if prey else (255, 116, 91, 115)
                rect = pg.Rect(round((x - r) * cell), round((y - r) * cell),
                               round((2 * r + 1) * cell), round((2 * r + 1) * cell))
                pg.draw.rect(self.overlay, color, rect, 1)
                if cfg.scenario.startswith('information_gap') and index == 1:
                    food_rect = pg.Rect(round((x - 1) * cell), round((y - 1) * cell),
                                        round(3 * cell), round(3 * cell))
                    pg.draw.rect(self.overlay, (120, 230, 245, 210), food_rect, 2)
            for (x, y), symbol in zip(sim.emitters[0].tolist(), symbols):
                if symbol:
                    color = pg.Color(SIGNALS[symbol])
                    pg.draw.circle(self.overlay, (color.r, color.g, color.b, 115),
                                   (round((x + 0.5) * cell), round((y + 0.5) * cell)),
                                   round(cfg.sound_radius * cell), 1)
            self.window.blit(self.overlay, (0, 0))

        for index, alive in zip(sim.food.flatten().tolist(), sim.food_alive.flatten().tolist()):
            if alive:
                x, y = index % cfg.grid_size, index // cfg.grid_size
                carrot = self._sprite("food", max(8, round(cell * 0.60)))
                self.window.blit(carrot, carrot.get_rect(center=(round((x + 0.5) * cell),
                                                                 round((y + 0.5) * cell))))

        occupants = defaultdict(list)
        for index, point in enumerate(agents):
            occupants[tuple(point)].append(index)
        for (x, y), slots in occupants.items():
            columns = min(3, len(slots))
            rows = (len(slots) + columns - 1) // columns
            size = max(8, round(cell * 0.81 / max(columns, rows)))
            for index, slot in enumerate(slots):
                px = round((x + (index % columns + 0.5) / columns) * cell)
                py = round((y + (index // columns + 0.5) / rows) * cell)
                name = "hare" if slot < cfg.n_prey else "wolf"
                sprite = self._sprite(name, size)
                self.window.blit(sprite, sprite.get_rect(center=(px, py)))
                if cfg.scenario.startswith('information_gap') and slot in (0,1):
                    marker = '#ffce62' if slot == 0 else '#69dcf0'
                    pg.draw.circle(self.window, marker, (px,py), max(5,size//2+2), 1)
                if cfg.version==2:
                    left = (float(sim.env.health[0,slot])/(10*cfg.hp) if slot<cfg.n_prey
                            else 1-int(sim.env.wolf_age[0,slot-cfg.n_prey])/cfg.wolf_limit)
                    ybar=min(FIELD-4,py+size//2)
                    pg.draw.rect(self.window, INK,(px-size//2,ybar,size,4))
                    pg.draw.rect(self.window, "#6be780" if left>.3 else "#ff544c",
                                 (px-size//2,ybar,round(size*left),3))
                    if slot==sim.selected:
                        pg.draw.rect(self.window,GOLD,(px-size//2,py-size//2,size,size),1)
                symbol = symbols[slot]
                if symbol:
                    bx = min(FIELD - 9, max(9, px + size // 3))
                    by = max(8, py - size // 2)
                    self.bubble(symbol, bx, by)
        self.draw_hud(fps)

    def bubble(self, symbol: int, x: int, y: int) -> None:
        pg.draw.rect(self.window, INK, (x - 8, y - 8, 16, 15))
        pg.draw.rect(self.window, SIGNALS[symbol], (x - 6, y - 6, 12, 11))
        pg.draw.rect(self.window, INK, (x - 3, y + 6, 5, 3))
        pg.draw.rect(self.window, SIGNALS[symbol], (x - 2, y + 4, 3, 3))
        self.text(symbol, 12, (x, y - 1), INK, "center")

    def draw_hud(self, fps: float) -> None:
        sim = self.sim
        pg.draw.rect(self.window, PANEL, (FIELD, 0, WIDTH - FIELD, HEIGHT))
        pg.draw.line(self.window, BORDER, (FIELD, 0), (FIELD, HEIGHT), 3)
        x, right = FIELD + 17, WIDTH - 17
        self.text(self.fit_text(sim.name, 20, right - x), 20, (x, 17))
        paused = self.state is Screen.PAUSED
        self.text("PAUSED" if paused else "RUNNING", 14, (x, 45), GOLD if paused else SUBTLE)
        pg.draw.line(self.window, BORDER, (x, 68), (right, 68), 2)
        for index, (label, value) in enumerate((
            ("Step", f"{sim.step:03d}/{sim.config.max_steps}"),
            ("Caught hares", sim.catches), ("Food eaten", sim.eaten),
            ("Channel", sim.channel_label), ("FPS", f"{fps:.0f}"), ("Steps/s", self.rate),
        )):
            y = 82 + index * 23
            self.text(label, 14, (x, y), SUBTLE)
            self.text(value, 14, (right, y), TEXT, "topright")

        pg.draw.line(self.window, BORDER, (x, 227), (right, 227), 2)
        self.text("SYMBOLS", 14, (x, 241), GOLD)
        self.text("WOLVES", 14, (right - 70, 241), SUBTLE, "topright")
        self.text("HARES", 14, (right, 241), SUBTLE, "topright")
        hare, wolf = sim.counts.tolist()
        for symbol in range(1, sim.config.symbols):
            y = 264 + (symbol - 1) * 22
            pg.draw.rect(self.window, SIGNALS[symbol], (x, y, 17, 16))
            self.text(symbol, 12, (x + 8, y + 8), INK, "center")
            self.text(wolf[symbol], 14, (right - 70, y), TEXT, "topright")
            self.text(hare[symbol], 14, (right, y), TEXT, "topright")
        pg.draw.line(self.window, BORDER, (x, 425), (right, 425), 2)
        cfg = sim.config
        if cfg.version==2 and cfg.symbols<=3:
            a = sim.selected
            if a<cfg.n_prey:
                age=int(sim.env.age[0,a])
                value=f"HP {float(sim.env.health[0,a])/10:g}  " + (f"Full {cfg.satiety-age}" if age<cfg.satiety else f"Hungry {age-cfg.satiety}")
            else:
                value=f"Hunt {cfg.wolf_limit-int(sim.env.wolf_age[0,a-cfg.n_prey])} left"
            for i,line in enumerate((f"Starved H/W: {sim.starved}/{sim.wolf_dead}",f"Matched calls: {sim.helped}",
                                     f"#{a+1}  {value}",f"Trained: {sim.policies.config.channel_mode if sim.policies else 'random'}")):
                self.text(line,14,(x,322+i*23),GOLD if i==2 else TEXT)
            if cfg.scenario.startswith('information_gap'):
                self.text('Gold: sender  Cyan: listener',12,(x,408),SUBTLE)
        shortcuts = (
            ("SPACE", "Pause / resume"), ("RIGHT", "Step while paused"),
            ("UP / DOWN", "Speed"), ("M", "Channel intervention"),
            ("V", "Vision / sound ranges"), ("R", "Restart"), ("ESC", "Menu"),
        )
        for index, (key, action) in enumerate(shortcuts):
            y = 443 + 19 * index
            self.text(key, 12, (x, y), GOLD)
            self.text(action, 12, (right, y), SUBTLE, "topright")

    def draw(self, fps: float) -> None:
        if self.state is Screen.MENU:
            self.draw_menu()
        else:
            self.draw_game(fps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="torch device for inference (default: cpu)")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--mode", choices=MENU_MODES)
    parser.add_argument("--name", default="")
    args = parser.parse_args()
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    pg.display.init()
    pg.font.init()
    try:
        window = pg.display.set_mode((WIDTH, HEIGHT))
        pg.display.set_caption("Wolves & Hares: EMCOM 8-BIT")
        viewer = Viewer(window, args.device, args.seed)
        if args.mode:
            if args.checkpoint:
                viewer.checkpoint_index=viewer.checkpoints.index(args.checkpoint.resolve())
            viewer.mode_index=MENU_MODES.index(args.mode)
            viewer.simulation_name=args.name
            viewer.start()
            if viewer.error:
                raise RuntimeError(viewer.error)
        clock = pg.time.Clock()
        while viewer.running:
            elapsed = clock.tick(60) / 1000
            for event in pg.event.get():
                viewer.handle(event)
            viewer.tick(elapsed)
            viewer.draw(clock.get_fps())
            pg.display.flip()
    finally:
        pg.quit()


if __name__ == "__main__":
    main()
