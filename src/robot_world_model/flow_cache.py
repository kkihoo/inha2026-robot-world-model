"""학습 영상의 광류를 latent 격자로 줄이고, 그 광류를 따라 움직인 노이즈를 미리 만든다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .lerobot import (
    decode_frames,
    discover_datasets,
    held_out,
    letterbox,
    nearest_rows,
    read_episode,
    reserved_episodes,
    to_uint8,
)
from .paths import (
    ACTION_STEPS,
    HEIGHT,
    LATENT_CHANNELS,
    LATENT_FRAMES,
    MODEL_FRAMES,
    TEMPORAL_COMPRESSION,
    WIDTH,
)
from .warped_noise import warp_sequence

LATENT_HEIGHT, LATENT_WIDTH = HEIGHT // 8, WIDTH // 8


def image_flows(frames: np.ndarray) -> np.ndarray:
    """연속한 프레임 사이의 Farneback 광류 `[T-1,H,W,2]`(dy, dx)."""

    import cv2

    grays = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    flows = [
        cv2.calcOpticalFlowFarneback(
            before,
            after,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        for before, after in zip(grays, grays[1:])
    ]
    return np.stack(flows)[..., ::-1].astype(np.float32)


def to_latent_flows(flows: np.ndarray) -> np.ndarray:
    """광류 `[16,H,W,2]`를 latent 프레임 사이의 변위 `[4,32,40,2]`로 줄인다."""

    steps, height, width, _ = flows.shape
    if steps % TEMPORAL_COMPRESSION:
        raise ValueError(f"광류 수는 {TEMPORAL_COMPRESSION}의 배수여야 한다: {steps}")
    blocks = flows.reshape(
        steps, LATENT_HEIGHT, height // LATENT_HEIGHT, LATENT_WIDTH, width // LATENT_WIDTH, 2
    )
    latent = blocks.mean(axis=(2, 4)) / 8.0
    grouped = latent.reshape(-1, TEMPORAL_COMPRESSION, LATENT_HEIGHT, LATENT_WIDTH, 2).sum(axis=1)
    # 가려짐 경계에서 광류가 수십 칸까지 튀는 값을 자른다.
    return np.clip(grouped, -12.0, 12.0).astype(np.float32)


def build_flow_cache(train_root: Path, output: Path, *, count: int = 10_000, seed: int = 20260818) -> int:
    """에피소드와 카메라 쌍마다 구간 하나를 골라 warped noise를 저장하고 개수를 돌려준다."""

    reserved = reserved_episodes(discover_datasets(train_root, ACTION_STEPS))
    windows = [
        (record, episode, camera)
        for record in discover_datasets(train_root, MODEL_FRAMES)
        for episode in record.episodes
        if (record.path, episode.index) not in reserved and not held_out(record.path, episode.index)
        for camera in record.cameras
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(windows)

    rows, flows = [], []
    for record, episode, camera in windows[:count]:
        try:
            data_path, video_path = record.files(train_root, episode.index, camera)
            _, timestamps = read_episode(data_path, episode.length)
            start = int(rng.integers(0, max(1, episode.starts)))
            frames = decode_frames(video_path, nearest_rows(timestamps, start, MODEL_FRAMES))
        except (OSError, ValueError, IndexError) as error:
            print(f"건너뜀 {record.path} 에피소드 {episode.index}: {error}", flush=True)
            continue
        canvas = to_uint8(letterbox(frames, HEIGHT, WIDTH)).permute(1, 2, 3, 0).numpy()
        flows.append(to_latent_flows(image_flows(canvas)).astype(np.float16))
        rows.append(
            {
                "dataset_path": record.path,
                "episode_index": episode.index,
                "camera_key": camera,
                "start_index": start,
            }
        )
        if len(rows) % 200 == 0:
            print(f"광류 {len(rows)}/{len(windows[:count])}", flush=True)
    if not rows:
        raise RuntimeError("광류를 만든 구간이 없다")

    output.mkdir(parents=True, exist_ok=True)
    noise = np.lib.format.open_memmap(
        output / "warped_noise.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(rows), LATENT_CHANNELS, LATENT_FRAMES, LATENT_HEIGHT, LATENT_WIDTH),
    )
    for position, flow in enumerate(flows):
        noise[position] = window_noise(flow, seed + position)
    noise.flush()
    (output / "index.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return len(rows)


def window_noise(flow: np.ndarray, seed: int) -> np.ndarray:
    """latent 광류 하나에서 `[16,5,32,40]` 노이즈를 만든다."""

    forward = np.rint(flow.astype(np.float32)).astype(np.int64)
    initial = np.random.default_rng(seed).standard_normal((LATENT_CHANNELS, *flow.shape[1:3]))
    # 역방향 광류는 따로 구하지 않고 부호만 바꾼다.
    return warp_sequence(initial, forward, -forward, seed=seed).transpose(1, 0, 2, 3).astype(np.float16)
