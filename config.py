"""Grid and communication settings."""

from dataclasses import dataclass, fields
import math
from typing import Literal


ChannelMode = Literal["closed", "open"]
MOVE_OFFSETS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))
MOVE_COUNT = len(MOVE_OFFSETS)
MESSAGE_COUNT = 8
SELF_FEATURES = MOVE_COUNT + MESSAGE_COUNT
MESSAGE_FEATURES = MESSAGE_COUNT + 3
VISION_CHANNELS = 4


@dataclass(frozen=True)
class EnvConfig:
    batch_size: int = 32
    grid_size: int = 15
    n_prey: int = 6
    n_pred: int = 3
    n_food_patches: int = 2
    max_steps: int = 300
    prey_vision: int = 3
    pred_vision: int = 4
    sound_radius: float = 10.0
    max_messages: int = 8
    channel_mode: ChannelMode = "open"
    c_signal: float = 0.0
    initial_prey_energy: float = 1.0
    prey_food_reward: float = 1.0
    prey_alive_reward: float = 0.01
    prey_caught_penalty: float = -2.0
    prey_own_reward_weight: float = 0.8
    predator_catch_reward: float = 3.0
    predator_step_reward: float = -0.01
    seed: int = 0
    device: str = "cuda"

    version: int = 1
    symbols: int = 8
    hp: int = 100
    satiety: int = 10
    damage: int = 10  # tenths of HP
    increment: int = 1
    wolf_limit: int = 20
    starvation: float = -5.
    help_reward: float = 2.
    invite_radius: int = 2
    invite_window: int = 15
    stage: str = "joint"  # chase / listen / lure / joint
    muted: bool = False
    message_geometry: str = 'exact'
    scenario: str = 'standard'
    exclude_zero_rotation: bool = False  # evaluation-only held-out orientations
    initial_help_feedback: float = 0.0  # optional role-specific curriculum control
    gap_listener_food_vision: int = 1

    @property
    def state_size(self):
        return MOVE_COUNT + self.symbols + 3 * (self.version == 2)

    @property
    def n_agents(self) -> int:
        return self.n_prey + self.n_pred

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self,field.name)
            if isinstance(value,float) and not math.isfinite(value):
                raise ValueError(f"{field.name} must be finite")
            if isinstance(field.default,int) and not isinstance(field.default,bool) and type(value) is not int:
                raise ValueError(f"{field.name} must be an integer")
        if self.version not in (1, 2) or self.stage not in ('chase','listen','lure','joint'):
            raise ValueError('Invalid version or stage')
        if self.message_geometry not in ('exact','bearing','none'):
            raise ValueError('Unknown message geometry')
        if self.scenario not in ('standard', 'information_gap', 'information_gap_blind', 'information_gap_blind_fixed',
                                 'information_gap_blind_urgent', 'information_gap_blind_fixed_urgent',
                                 'information_gap_blind_fixed_shifted_urgent', 'information_gap_fixed_urgent'):
            raise ValueError('Unknown scenario')
        if self.exclude_zero_rotation and self.scenario not in ('information_gap','information_gap_blind','information_gap_blind_urgent'):
            raise ValueError('Rotation holdout needs a rotated information-gap scenario')
        if self.scenario.startswith('information_gap') and (
            self.version != 2 or self.grid_size != 15 or self.n_prey != 6 or
            self.n_pred != 0 or self.n_food_patches != 2 or self.prey_vision not in (2,3)
        ):
            raise ValueError('information_gap requires a 15x15 world, 6 hares, 2 patches, vision 2 or 3 and no wolves')
        if self.scenario.startswith('information_gap') and (
            self.satiety < 1 or self.hp*10 <= self.damage*10 + self.increment*45
        ):
            raise ValueError('information_gap needs a sated sender and a living hungry listener')
        if self.scenario.endswith('_urgent') and self.hp*10 <= self.damage*30 + self.increment*435:
            raise ValueError('urgent listener must start alive')
        if self.initial_help_feedback < 0 or (self.initial_help_feedback and not self.scenario.endswith('_urgent')):
            raise ValueError('Initial help feedback is nonnegative and only supported in urgent curricula')
        if self.scenario.startswith('information_gap') and not 1 <= self.gap_listener_food_vision <= self.prey_vision:
            raise ValueError('Invalid food vision for the information-gap listener')
        if self.version == 2:
            if min(self.hp,self.damage,self.wolf_limit,self.invite_window,self.prey_vision,self.pred_vision)<1 or min(self.satiety,self.increment,self.invite_radius)<0:
                raise ValueError('Invalid hunger, vision or invitation settings')
            if not 3 <= self.symbols <= 8 or self.max_messages != self.n_agents-1:
                raise ValueError('Use 3..8 symbols and one slot per other agent')
        elif self.symbols != 8:
            raise ValueError('Version 1 requires eight symbols')
        if self.batch_size < 1 or self.n_prey < 2 or self.n_pred < (1 if self.version==1 else 0):
            raise ValueError("Need a positive batch, two prey, and nonnegative predators in v2")
        if self.grid_size < 2 or self.n_food_patches < 1 or self.max_steps < 1:
            raise ValueError("Invalid map size, food patch count, or episode length")
        if not 1 <= self.max_messages < self.n_agents:
            raise ValueError("max_messages must be between 1 and n_agents - 1")
        if min(self.prey_vision, self.pred_vision) < 0 or self.sound_radius <= 0:
            raise ValueError("Invalid vision or sound radius")
        if self.channel_mode not in ("open", "closed") or self.c_signal < 0:
            raise ValueError("Invalid channel mode or signal cost")
        if not 0 <= self.prey_own_reward_weight <= 1:
            raise ValueError("prey_own_reward_weight must be in [0, 1]")
        # A blocked cell can cover at most four candidate 2x2 anchors.
        blocked_cells = self.n_agents + 4 * (self.n_food_patches - 1)
        if (self.grid_size - 1) ** 2 <= 4 * blocked_cells:
            raise ValueError("Map is too small to guarantee free anchors for food respawns")
