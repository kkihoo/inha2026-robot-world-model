"""생성 영상의 후처리. 생성 영상과 입력 첫 프레임만 쓴다."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

MOTION_THRESHOLD = 0.10
MOTION_QUANTILE = 0.70
SMOOTHING_KERNEL = 9
DILATION_KERNEL = 17
FEATHER_KERNEL = 9


def _pool(pool, mask: Tensor, kernel: int) -> Tensor:
    """프레임마다 크기를 유지하는 2D pooling을 적용한다."""

    frames = mask.transpose(1, 2).flatten(0, 1)
    pooled = pool(frames, kernel_size=kernel, stride=1, padding=kernel // 2)
    return pooled.unflatten(0, (mask.shape[0], mask.shape[2])).transpose(1, 2)


@torch.no_grad()
def static_anchor(video: Tensor, first_frame: Tensor) -> Tensor:
    """움직이지 않은 픽셀을 입력 첫 프레임의 픽셀로 되돌린다.

    `video`는 `[B,3,T,H,W]`, `first_frame`은 `[B,3,1,H,W]`이고 범위는 [-1,1]이다.
    한 번이라도 움직인 자리는 clip이 끝날 때까지 생성 결과를 유지한다.
    """

    if video.ndim != 5 or video.shape[1] != 3:
        raise ValueError("video는 [B,3,T,H,W]여야 한다")
    if first_frame.shape != (video.shape[0], 3, 1, *video.shape[3:]):
        raise ValueError("first_frame은 video와 크기가 같은 [B,3,1,H,W]여야 한다")

    generated = video.float()
    observed = first_frame.to(device=video.device, dtype=torch.float32)
    difference = (generated - observed).abs().mean(dim=1, keepdim=True)
    smoothed = _pool(F.avg_pool2d, difference, SMOOTHING_KERNEL)
    threshold = torch.quantile(smoothed.flatten(3), MOTION_QUANTILE, dim=-1)
    threshold = threshold.clamp_min(MOTION_THRESHOLD)[..., None, None]
    moving = (smoothed > threshold).float()
    moving[:, :, 0] = 0.0
    moving = moving.cummax(dim=2).values

    mask = _pool(F.max_pool2d, moving, DILATION_KERNEL)
    mask = _pool(F.avg_pool2d, mask, FEATHER_KERNEL).clamp(0.0, 1.0)
    mask[:, :, 0] = 0.0
    anchored = mask * generated + (1.0 - mask) * observed
    anchored[:, :, :1] = observed
    return anchored.to(video.dtype).clamp(-1.0, 1.0)


def to_delivery(video: Tensor, first_frame: Tensor) -> Tensor:
    """256x320 생성 결과를 제출 규격 320x512로 옮기고 첫 프레임을 입력과 같게 둔다."""

    if video.ndim != 5 or tuple(video.shape[-2:]) != (256, 320):
        raise ValueError(f"video는 [B,3,T,256,320]이어야 한다: {tuple(video.shape)}")
    if first_frame.shape != (3, 1, 320, 512):
        raise ValueError(f"first_frame은 [3,1,320,512]여야 한다: {tuple(first_frame.shape)}")
    batch, _, frames = video.shape[:3]
    # 640x480 입력은 256x320 안에서 8..248행을 차지하고, 320x512에서는 42..469열을 차지한다.
    content = video[..., 8:248, :].transpose(1, 2).flatten(0, 1)
    content = F.interpolate(
        content, size=(320, 427), mode="bilinear", align_corners=False, antialias=True
    ).clamp(-1.0, 1.0)
    output = video.new_full((batch, 3, frames, 320, 512), -1.0)
    output[..., 42:469] = content.unflatten(0, (batch, frames)).transpose(1, 2)
    output[:, :, :1] = first_frame.unsqueeze(0).to(output)
    return output
