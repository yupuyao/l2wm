"""History-conditioned low-rank updates for standardized action blocks."""
import math

import torch
from torch import nn


class Factors(nn.Module):
    def __init__(self, hidden, heads, d, r):
        super().__init__()
        self.u = nn.Linear(hidden, heads * d * r)
        self.v = nn.Linear(hidden, heads * r * d)
        for layer, fan in [(self.u, d * r), (self.v, d)]:
            nn.init.normal_(layer.weight, std=1 / math.sqrt(hidden * fan))
            nn.init.normal_(layer.bias, std=1 / math.sqrt(fan))

    def forward(self, hidden):
        left, right = hidden.chunk(2, dim=-1)
        return self.u(left), self.v(right)


class MuLO(nn.Module):
    """Read and write in groups, mix across all rank coordinates."""

    def __init__(self, input_dim, action_dim, num_frames=3, rank=32, heads=4,
                 state_hidden_dim=192, action_hidden_dim=768):
        super().__init__()
        if min(input_dim, action_dim, heads, num_frames, rank) < 1 or input_dim % heads or rank % heads:
            raise ValueError("Use positive dimensions with heads dividing input_dim and rank")
        self.input_dim, self.action_dim = input_dim, action_dim
        self.num_frames, self.heads, self.rank = num_frames, heads, rank
        self.d, self.r = input_dim // heads, rank // heads
        self.scale = heads / (rank * math.sqrt(input_dim))
        self.state_mlp = nn.Sequential(
            nn.Linear(input_dim * num_frames, 2 * state_hidden_dim), nn.GELU(),
            Factors(state_hidden_dim, heads, self.d, self.r),
        )
        nn.init.normal_(self.state_mlp[0].weight, std=1 / math.sqrt(input_dim * num_frames))
        nn.init.zeros_(self.state_mlp[0].bias)
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, action_hidden_dim), nn.SiLU(),
            nn.Linear(action_hidden_dim, rank * rank),
        )
        nn.init.zeros_(self.action_encoder[-1].weight)
        nn.init.zeros_(self.action_encoder[-1].bias)

    def rollout_features(self, z, actions, *, terminal_only=False):
        if (actions.ndim != 3 or actions.size(1) == 0 or actions.size(2) != self.action_dim
                or z.shape != (actions.size(0), self.input_dim)):
            raise ValueError("Expected [B,D] and nonempty [B,T,action_dim]")
        # All candidates and time steps share one batched action-network call.
        gates = self.action_encoder(actions.transpose(0, 1).contiguous())
        gates = gates.unflatten(-1, (self.rank, self.rank)) * self.scale
        dtype = z.dtype
        with torch.autocast(device_type=z.device.type, enabled=False):
            state = z.to(self.state_mlp[0].weight.dtype)
            history = state.repeat(1, self.num_frames)
            outputs = []
            for i, gate in enumerate(gates.to(state.dtype).unbind()):
                state = self._step(state, history, gate)
                if not terminal_only:
                    outputs.append(state)
                if i + 1 < actions.size(1):
                    history = torch.cat((state, history[:, :-self.input_dim]), dim=1)
            return (state if terminal_only else torch.stack(outputs, 1)).to(dtype)

    def _step(self, state, history, gate):
        u, v = self.state_mlp(history)
        u = u.view(-1, self.heads, self.d, self.r)
        v = v.view(-1, self.heads, self.r, self.d)
        x = state.reshape(-1, self.heads, 1, self.d)
        read = (v * x).sum(-1).flatten(1)
        mixed = (gate @ read.unsqueeze(-1)).view(-1, self.heads, 1, self.r)
        return state + (u * mixed).sum(-1).flatten(1)

    def forward(self, z, actions):
        """Parallel teacher-forced predictions. Pad missing history with z0."""
        b, t, d = z.shape
        if actions.shape != (b, t, self.action_dim):
            raise ValueError("One action block is required per observed state")
        lag = torch.arange(self.num_frames, device=z.device)
        indices = (torch.arange(t, device=z.device)[:, None] - lag).clamp_min(0)
        history = z[:, indices].reshape(b*t, -1)
        gates = self.action_encoder(actions).reshape(b*t, self.rank, self.rank) * self.scale
        with torch.autocast(device_type=z.device.type, enabled=False):
            dtype = self.state_mlp[0].weight.dtype
            pred = self._step(z.reshape(b*t, d).to(dtype), history.to(dtype), gates.to(dtype))
        return pred.reshape(b, t, d).to(z.dtype)
