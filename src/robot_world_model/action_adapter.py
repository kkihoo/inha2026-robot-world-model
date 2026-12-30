"""action 16개를 토큰으로 바꿔 모든 DiT block에서 참조하게 하는 cross-attention.

Cosmos의 기본 경로는 action을 4개씩 묶어 timestep 임베딩에 더하므로 모든 화면 위치에
같은 신호가 간다. 이 모듈은 화면 토큰마다 필요한 시점의 action을 골라 보게 한다.
최종 제출에서는 함께 학습만 하고 추론에서는 `output_scale=0`으로 꺼 두었다.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .paths import ACTION_DIM, ACTION_STEPS


@dataclass(frozen=True)
class AdapterConfig:
    model_channels: int = 2048
    token_channels: int = 256
    inner_channels: int = 256
    heads: int = 4

    def __post_init__(self) -> None:
        if self.inner_channels % self.heads:
            raise ValueError("inner_channels는 heads로 나누어떨어져야 한다")


class ActionTokenizer(nn.Module):
    """action과 직전 action과의 차이를 묶어 step마다 토큰 하나로 만든다."""

    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        hidden = config.token_channels * 2
        self.project = nn.Sequential(
            nn.Linear(ACTION_DIM * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, config.token_channels),
        )
        self.step_embedding = nn.Parameter(torch.randn(ACTION_STEPS, config.token_channels) * 0.02)
        self.norm = nn.LayerNorm(config.token_channels)

    def forward(self, action: Tensor) -> Tensor:
        if action.ndim != 3 or action.shape[1:] != (ACTION_STEPS, ACTION_DIM):
            raise ValueError(f"action은 [B,{ACTION_STEPS},{ACTION_DIM}]이어야 한다")
        # 학습은 float32, 추론은 bfloat16이라 입력을 모듈의 현재 dtype에 맞춘다.
        action = action.to(self.step_embedding.dtype)
        delta = torch.cat([action[:, :1] * 0.0, action[:, 1:] - action[:, :-1]], dim=1)
        tokens = self.project(torch.cat([action, delta], dim=-1))
        return self.norm(tokens + self.step_embedding)


class ActionCrossAttention(nn.Module):
    """화면 토큰이 query, action 토큰이 key와 value인 block 하나의 attention."""

    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        self.heads = config.heads
        self.norm = nn.LayerNorm(config.model_channels)
        self.to_q = nn.Linear(config.model_channels, config.inner_channels, bias=False)
        self.to_k = nn.Linear(config.token_channels, config.inner_channels, bias=False)
        self.to_v = nn.Linear(config.token_channels, config.inner_channels, bias=False)
        self.to_out = nn.Linear(config.inner_channels, config.model_channels, bias=False)
        # 0에서 시작하면 붙인 직후의 출력이 기존 모델과 완전히 같다.
        nn.init.zeros_(self.to_out.weight)

    def forward(self, x: Tensor, tokens: Tensor) -> Tensor:
        def split(value: Tensor) -> Tensor:
            return value.view(value.shape[0], value.shape[1], self.heads, -1).transpose(1, 2)

        attended = torch.nn.functional.scaled_dot_product_attention(
            split(self.to_q(self.norm(x))), split(self.to_k(tokens)), split(self.to_v(tokens))
        )
        return self.to_out(attended.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))


class ActionAdapter(nn.Module):
    """토큰화 하나와 block마다 하나씩의 attention. `output_scale`은 추론에서만 바꾼다."""

    def __init__(self, blocks: int, config: AdapterConfig) -> None:
        super().__init__()
        self.output_scale = 1.0
        self.tokenizer = ActionTokenizer(config)
        self.attentions = nn.ModuleList([ActionCrossAttention(config) for _ in range(blocks)])

    def add_to(self, depth: int, hidden: Tensor, tokens: Tensor) -> Tensor:
        """block 출력 `[B,T,H,W,D]`에 action attention의 결과를 더한다."""

        flat = hidden.flatten(1, 3)
        delta = self.attentions[depth](flat, tokens.to(flat.dtype))
        if self.output_scale != 1.0:
            delta = delta * self.output_scale
        return (flat + delta).reshape(hidden.shape)
