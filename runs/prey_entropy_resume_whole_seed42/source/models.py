"""Recurrent policies with independent movement and message heads."""

import torch
from torch import Tensor, nn

from config import MESSAGE_COUNT, MESSAGE_FEATURES, MOVE_COUNT, SELF_FEATURES, VISION_CHANNELS
from env import SpeciesObservation


class ActorCritic(nn.Module):
    hidden_size = 128

    def __init__(self, vision_radius: int, use_attention: bool = True, config=None) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size if config else 128
        self.state_size = config.state_size if config else SELF_FEATURES
        symbols = config.symbols if config else MESSAGE_COUNT
        # The first convolution preserves size. The second maps 2R+1 to R.
        conv_side = vision_radius
        if conv_side < 1:
            raise ValueError("The vision encoder needs a radius of at least 1")
        self.vision_encoder = nn.Sequential(
            nn.Conv2d(VISION_CHANNELS, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * conv_side**2, 64),
            nn.ReLU(),
        )
        self.message_projection = nn.Linear(symbols + 3, 32)
        self.use_attention = use_attention
        if use_attention:
            self.query_projection = nn.Linear(64 + self.state_size, 32)
            self.attention = nn.MultiheadAttention(32, 2, batch_first=True)
        self.core = nn.Sequential(nn.Linear(64 + 32 + self.state_size, self.hidden_size), nn.ReLU())
        self.gru = nn.GRU(self.hidden_size, self.hidden_size)
        self.move_head = nn.Linear(self.hidden_size, MOVE_COUNT)
        self.msg_head = nn.Linear(self.hidden_size, symbols)
        self.value_head = nn.Linear(self.hidden_size, 1)
        for head in (self.move_head, self.msg_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def initial_hidden(self, *agent_shape: int) -> Tensor:
        return self.value_head.weight.new_zeros((*agent_shape, self.hidden_size))

    def encode(self, observation: SpeciesObservation) -> Tensor:
        vision = observation.vision
        leading = vision.shape[:-3]
        vision_features = self.vision_encoder(vision.reshape(-1, *vision.shape[-3:]))
        own_state = observation.self_state.reshape(-1, self.state_size)
        messages = observation.messages.reshape(-1, *observation.messages.shape[-2:])
        mask = observation.msg_mask.reshape(-1, messages.size(1))
        projection = self.message_projection(messages)
        if self.use_attention:
            has_message = mask.any(dim=1, keepdim=True)
            # An all-masked attention row is undefined. Expose one padding slot
            # in empty rows, then explicitly erase the result of those rows.
            safe_mask = mask.clone()
            safe_mask[:, :1] |= ~has_message
            query = self.query_projection(torch.cat((vision_features, own_state), dim=-1))
            features, _ = self.attention(
                query[:, None], projection, projection,
                key_padding_mask=~safe_mask, need_weights=False,
            )
            message_features = features[:, 0].masked_fill(~has_message, 0.0)
        else:
            active = projection.relu().masked_fill(~mask[..., None], 0.0)
            message_features = active.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        core = self.core(torch.cat((vision_features, message_features, own_state), dim=-1))
        return core.reshape(*leading, self.hidden_size)

    def _heads(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return (
            self.move_head(features).float(),
            self.msg_head(features).float(),
            self.value_head(features).squeeze(-1).float(),
        )

    def forward(
        self, observation: SpeciesObservation, hidden: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Infer one tick from (B, N, ...) observations and (B, N, H) memory."""
        features = self.encode(observation)
        output, next_hidden = self.gru(
            features.reshape(1, -1, self.hidden_size),
            hidden.reshape(1, -1, self.hidden_size).contiguous(),
        )
        return (*self._heads(output.reshape_as(features)), next_hidden.reshape_as(hidden))

    def forward_sequence(
        self, observation: SpeciesObservation, hidden: Tensor, reset: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Replay (T, N, ...) chunks, clearing memory before marked observations."""
        features = self.encode(observation)
        memory = hidden.masked_fill(reset[0, :, None], 0.0).unsqueeze(0)
        # A reset at the first frame only changes the initial state. Group by
        # interior resets so clean chunks use one cuDNN call for all T frames.
        has_reset = reset[1:].any(dim=0).cpu()
        reset_indices = has_reset.nonzero(as_tuple=True)[0]
        if reset_indices.numel() == 0:
            return self._heads(self.gru(features, memory)[0])
        if reset_indices.numel() == hidden.size(0):
            return self._heads(self._reset_scan(features, memory, reset))

        clean_indices = (~has_reset).nonzero(as_tuple=True)[0].to(features.device)
        reset_indices = reset_indices.to(features.device)
        clean, _ = self.gru(
            features.index_select(1, clean_indices), memory.index_select(1, clean_indices)
        )
        dirty = self._reset_scan(
            features.index_select(1, reset_indices),
            memory.index_select(1, reset_indices),
            reset.index_select(1, reset_indices),
        )
        merged = features.new_empty(features.shape, dtype=clean.dtype)
        merged.index_copy_(1, clean_indices, clean)
        merged.index_copy_(1, reset_indices, dirty)
        return self._heads(merged)

    def _reset_scan(self, features: Tensor, memory: Tensor, reset: Tensor) -> Tensor:
        outputs = []
        for frame, clear in zip(features.unbind(), reset.unbind()):
            memory = memory.masked_fill(clear[None, :, None], 0.0)
            output, memory = self.gru(frame.unsqueeze(0), memory)
            outputs.append(output)
        return torch.cat(outputs, dim=0)



class PreyNet(ActorCritic):
    def __init__(self, vision_radius: int = 3, use_attention: bool = True, config=None) -> None:
        super().__init__(vision_radius, use_attention, config)


class PredatorNet(ActorCritic):
    def __init__(self, vision_radius: int = 4, use_attention: bool = True, config=None) -> None:
        super().__init__(vision_radius, use_attention, config)
