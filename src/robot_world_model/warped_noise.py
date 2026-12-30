"""광류를 따라 움직이는 학습용 노이즈.

Go-with-the-Flow(arXiv 2501.08331)의 Algorithm 1을 numpy로 구현했다. 노이즈를 보간으로
옮기면 이웃 픽셀끼리 상관이 생겨 정규분포가 깨진다. 이 방식은 한 픽셀의 노이즈를 여러
목적지로 나누거나 합칠 때 분산을 다시 맞춰, 옮긴 뒤에도 프레임마다 표준정규분포를 유지한다.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch
from torch import Tensor


def warp_step(
    noise: np.ndarray,
    density: np.ndarray,
    forward: np.ndarray,
    backward: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """노이즈 `[C,H,W]`를 한 프레임 옮긴다. flow는 정수 변위 `[H,W,2]`(dy, dx)다."""

    channels, height, width = noise.shape
    if density.shape != (height, width):
        raise ValueError("density는 노이즈 격자와 같은 [H,W]여야 한다")
    if forward.shape != (height, width, 2) or backward.shape != (height, width, 2):
        raise ValueError("flow는 [H,W,2] 정수 변위여야 한다")

    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")

    # 수축: 모든 원본 픽셀이 forward flow가 가리키는 목적지로 간다.
    dst_y = ys + forward[..., 0]
    dst_x = xs + forward[..., 1]
    inside = (dst_y >= 0) & (dst_y < height) & (dst_x >= 0) & (dst_x < width)
    src_index = (ys * width + xs)[inside]
    dst_index = (dst_y * width + dst_x)[inside]

    # 팽창: 아무도 오지 않은 목적지는 backward flow를 따라 원본을 찾는다.
    reached = np.zeros(height * width, dtype=bool)
    reached[dst_index] = True
    missing = ~reached
    if missing.any():
        miss_y, miss_x = np.divmod(np.flatnonzero(missing), width)
        back_y = miss_y + backward[miss_y, miss_x, 0]
        back_x = miss_x + backward[miss_y, miss_x, 1]
        valid = (back_y >= 0) & (back_y < height) & (back_x >= 0) & (back_x < width)
        if valid.any():
            src_index = np.concatenate([src_index, back_y[valid] * width + back_x[valid]])
            dst_index = np.concatenate([dst_index, np.flatnonzero(missing)[valid]])

    degree = np.bincount(src_index, minlength=height * width)
    flat_noise = noise.reshape(channels, -1)
    flat_density = density.reshape(-1)

    edges = src_index.size
    if edges == 0:
        return rng.standard_normal((channels, height, width)), np.ones((height, width))

    edge_degree = degree[src_index].astype(np.float64)

    # 원본 하나를 d갈래로 나눈다. 조각끼리는 독립이고 분산은 각각 1/d다.
    z = rng.standard_normal((channels, edges))
    z_sum = np.zeros((channels, height * width))
    np.add.at(z_sum.T, src_index, z.T)
    z_mean = z_sum[:, src_index] / edge_degree
    parts = flat_noise[:, src_index] / edge_degree + (z - z_mean) / np.sqrt(edge_degree)

    alpha = flat_density[src_index] / edge_degree

    accumulated = np.zeros((channels, height * width))
    np.add.at(accumulated.T, dst_index, (parts * alpha).T)
    density_out = np.zeros(height * width)
    np.add.at(density_out, dst_index, alpha)
    variance = np.zeros(height * width)
    np.add.at(variance, dst_index, alpha * alpha / edge_degree)

    empty = variance <= 0.0
    scale = np.where(empty, 1.0, np.sqrt(np.maximum(variance, 1e-12)))
    result = accumulated / scale
    if empty.any():
        result[:, empty] = rng.standard_normal((channels, int(empty.sum())))
        density_out[empty] = 1.0

    return result.reshape(channels, height, width), density_out.reshape(height, width)


def warp_sequence(
    initial: np.ndarray, forward_flows: np.ndarray, backward_flows: np.ndarray, seed: int = 0
) -> np.ndarray:
    """첫 노이즈를 flow `[T-1,H,W,2]`를 따라 옮겨 `[T,C,H,W]`를 만든다."""

    rng = np.random.default_rng(seed)
    out = np.empty((forward_flows.shape[0] + 1, *initial.shape), dtype=np.float64)
    out[0] = initial
    noise = initial.astype(np.float64)
    density = np.ones(initial.shape[1:])
    for index, (forward, backward) in enumerate(zip(forward_flows, backward_flows, strict=True)):
        noise, density = warp_step(noise, density, forward, backward, rng)
        out[index + 1] = noise
    return out


def degrade(
    warped: Tensor, minimum: float, maximum: float, generator: torch.Generator | None = None
) -> Tensor:
    """clip마다 비율을 뽑아 독립 노이즈를 섞는다. 분산은 1로 유지된다."""

    if not 0.0 <= minimum <= maximum <= 1.0:
        raise ValueError("섞는 비율은 0 <= minimum <= maximum <= 1이어야 한다")
    gamma = torch.empty(warped.shape[0], device=warped.device).uniform_(
        minimum, maximum, generator=generator
    )
    fresh = torch.empty_like(warped).normal_(generator=generator)
    gamma = gamma.view((-1,) + (1,) * (warped.ndim - 1))
    return ((1.0 - gamma) * warped + gamma * fresh) / ((1.0 - gamma) ** 2 + gamma**2).sqrt()


@contextlib.contextmanager
def replace_first_randn(replacement: Tensor):
    """블록 안에서 모양이 같은 첫 `torch.randn` 호출만 `replacement`로 바꾼다.

    Cosmos의 학습 함수는 노이즈를 내부에서 바로 뽑는다. 그 함수를 복사하지 않고
    warped noise를 넣기 위한 방법이며, 블록을 벗어나면 `torch.randn`은 원래대로 돌아온다.
    """

    original = torch.randn
    state = {"used": False}
    target = tuple(replacement.shape)

    def patched(*args, **kwargs):
        if not state["used"]:
            size = args[0] if args else kwargs.get("size")
            if size is not None and tuple(size) == target:
                state["used"] = True
                return replacement.to(
                    device=kwargs.get("device", replacement.device),
                    dtype=kwargs.get("dtype", replacement.dtype),
                )
        return original(*args, **kwargs)

    torch.randn = patched
    try:
        yield state
    finally:
        torch.randn = original
