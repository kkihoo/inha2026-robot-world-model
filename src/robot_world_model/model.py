"""Cosmos-Predict2.5 action 조건 모델의 학습 방식을 바꾼 클래스들."""

from __future__ import annotations

from typing import Any

import attrs
import torch
from cosmos_predict2._src.imaginaire.utils import log
from cosmos_predict2._src.predict2.action.models.action_conditioned_video2world_rectified_flow_model import (
    ActionVideo2WorldModelRectifiedFlow,
    Video2WorldModelRectifiedFlowConfig,
)
from torch import Tensor, nn

from .action_adapter import ActionAdapter, AdapterConfig
from .warped_noise import degrade, replace_first_randn

NOISE_SEED = 20260818


class ActionWorldModel(ActionVideo2WorldModelRectifiedFlow):
    """LoRA와 action embedder만 float32로 학습한다."""

    def build_net(self, keep_on_cpu: bool = False) -> nn.Module:
        network = super().build_net(keep_on_cpu=keep_on_cpu)
        embedders = [
            parameter
            for name, parameter in network.named_parameters()
            if "action_embedder_B_D" in name or "action_embedder_B_3D" in name
        ]
        if not embedders:
            raise RuntimeError("Cosmos action embedder를 찾지 못했다")
        for parameter in embedders:
            parameter.requires_grad_(True)
        return network

    def on_train_start(self, memory_format: torch.memory_format = torch.preserve_format) -> None:
        """Cosmos가 bfloat16으로 되돌린 학습 가중치를 float32로 복원한다."""

        # bfloat16은 유효 자릿수가 작아 학습률 5e-5의 갱신이 반올림으로 사라진다.
        super().on_train_start(memory_format)
        trainable = [p for p in self.net.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("학습할 파라미터가 없다")
        for parameter in trainable:
            parameter.data = parameter.data.to(torch.float32)
        log.info(f"float32로 학습하는 파라미터: {sum(p.numel() for p in trainable):,}")

    def training_step(self, data_batch: dict[str, Any], iteration: int) -> tuple[dict[str, Tensor], Tensor]:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            return super().training_step(data_batch, iteration)


@attrs.define(slots=False)
class WarpedNoiseConfig(Video2WorldModelRectifiedFlowConfig):
    """독립 노이즈를 섞는 비율의 범위."""

    degrade_minimum: float = 0.0
    degrade_maximum: float = 0.7


class WarpedNoiseModel(ActionWorldModel):
    """rectified flow의 노이즈를 광류를 따라 움직인 노이즈로 바꿔 학습한다."""

    config: WarpedNoiseConfig

    def training_step(self, data_batch: dict[str, Any], iteration: int) -> tuple[dict[str, Tensor], Tensor]:
        warped = data_batch["warped_noise"].float()
        if not torch.isfinite(warped).all():
            log.warning(f"iteration {iteration}: warped noise가 유한하지 않아 독립 노이즈로 학습한다")
            return super().training_step(data_batch, iteration)
        generator = torch.Generator(device=warped.device).manual_seed(NOISE_SEED + int(iteration))
        noise = degrade(warped, self.config.degrade_minimum, self.config.degrade_maximum, generator)
        with replace_first_randn(noise) as state:
            result = super().training_step(data_batch, iteration)
        if not state["used"]:
            raise RuntimeError(f"warped noise가 학습에 쓰이지 않았다: {tuple(noise.shape)}")
        return result


class AdapterModel(ActionWorldModel):
    """모든 DiT block의 출력에 action cross-attention을 더한다."""

    def build_net(self, keep_on_cpu: bool = False) -> nn.Module:
        network = super().build_net(keep_on_cpu=keep_on_cpu)
        blocks = list(network.blocks)
        adapter = ActionAdapter(
            len(blocks),
            AdapterConfig(
                model_channels=blocks[0].x_dim,
                token_channels=self.config.token_channels,
                inner_channels=self.config.inner_channels,
                heads=self.config.heads,
            ),
        )
        network.add_module("action_adapter", adapter)
        self._action_tokens = None
        for depth, block in enumerate(blocks):
            block.register_forward_hook(self._adapter_hook(adapter, depth))
        return network

    def _adapter_hook(self, adapter: ActionAdapter, depth: int):
        def hook(_module: nn.Module, _inputs: Any, output: Tensor) -> Tensor:
            if self._action_tokens is None:
                return output
            return adapter.add_to(depth, output, self._action_tokens)

        return hook

    def on_train_start(self, memory_format: torch.memory_format = torch.preserve_format) -> None:
        self.net.action_adapter.requires_grad_(True)
        super().on_train_start(memory_format)

    def denoise(self, noise: Tensor, xt_B_C_T_H_W: Tensor, timesteps_B_T: Tensor, condition: Any) -> Tensor:
        # block hook은 action을 인자로 받지 못하므로 한 번의 denoise 동안만 보관한다.
        self._action_tokens = self.net.action_adapter.tokenizer(condition.action)
        try:
            return super().denoise(noise, xt_B_C_T_H_W, timesteps_B_T, condition)
        finally:
            self._action_tokens = None


@attrs.define(slots=False)
class JointConfig(WarpedNoiseConfig):
    """warped noise 설정에 adapter 크기를 더한다."""

    token_channels: int = 256
    inner_channels: int = 256
    heads: int = 4


class JointModel(WarpedNoiseModel, AdapterModel):
    """warped noise로 학습하면서 action adapter를 함께 학습한다."""

    config: JointConfig
