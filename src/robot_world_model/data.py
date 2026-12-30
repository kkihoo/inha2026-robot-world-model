"""Cosmos 학습용 dataset과 dataloader."""

from __future__ import annotations

import bisect
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler

from .lerobot import (
    ActionStatistics,
    DatasetRecord,
    Episode,
    decode_frames,
    discover_datasets,
    letterbox,
    nearest_rows,
    read_episode,
    to_uint8,
)
from .paths import (
    ACTION_STATISTICS,
    ACTION_STEPS,
    FPS,
    HEIGHT,
    MODEL_FRAMES,
    TEXT_EMBEDDING,
    TRAIN_ROOT,
    WIDTH,
)


def load_text_embedding(path: str | Path = TEXT_EMBEDDING) -> Tensor:
    """문장 조건을 쓰지 않으므로 Cosmos가 제공하는 빈 문장 임베딩 `[512,D]`를 읽는다."""

    value = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(value, dict):
        tensors = [item for item in value.values() if isinstance(item, Tensor)]
        if len(tensors) != 1:
            raise ValueError(f"임베딩 텐서를 하나로 정할 수 없다: {path}")
        value = tensors[0]
    while value.ndim > 2 and value.shape[0] == 1:
        value = value.squeeze(0)
    if value.ndim != 2 or value.shape[0] != 512:
        raise ValueError(f"임베딩 모양이 [512,D]가 아니다: {tuple(value.shape)}")
    return value.to(torch.bfloat16).contiguous()


def cosmos_item(video: Tensor, action: Tensor, text_embedding: Tensor, key: str) -> dict[str, Any]:
    """Cosmos 모델이 받는 표본 하나."""

    size = [HEIGHT, WIDTH, HEIGHT, WIDTH]
    return {
        "video": video,
        "action": action,
        "t5_text_embeddings": text_embedding,
        "t5_text_mask": torch.ones(512, dtype=torch.int64),
        "fps": torch.tensor(float(FPS)),
        "image_size": torch.tensor(size, dtype=torch.float32),
        "num_frames": torch.tensor(MODEL_FRAMES, dtype=torch.int64),
        "padding_mask": torch.zeros(1, HEIGHT, WIDTH, dtype=torch.bfloat16),
        "ai_caption": "",
        "dataset_name": "so100",
        "__key__": key,
    }


class RobotWindowDataset(Dataset[dict[str, Any]]):
    """학습 영상의 모든 17프레임 구간. action은 앞 16프레임과 같은 시각의 값을 쓴다."""

    def __init__(self, train_root: str | Path, action_statistics: str | Path, text_embedding: str | Path) -> None:
        self.train_root = Path(train_root)
        self.statistics = ActionStatistics.load(action_statistics)
        self.text_embedding = load_text_embedding(text_embedding)
        self.blocks: list[tuple[DatasetRecord, Episode, str]] = []
        self.starts: list[int] = []
        self.dataset_ranges: dict[str, tuple[int, int]] = {}
        cursor = 0
        for record in discover_datasets(self.train_root, MODEL_FRAMES):
            begin = cursor
            for episode in record.episodes:
                for camera in record.cameras:
                    self.blocks.append((record, episode, camera))
                    self.starts.append(cursor)
                    cursor += episode.starts
            self.dataset_ranges[record.path] = (begin, cursor)
        self.total = cursor

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < self.total:
            raise IndexError(index)
        block = bisect.bisect_right(self.starts, index) - 1
        record, episode, camera = self.blocks[block]
        start = index - self.starts[block]
        data_path, video_path = record.files(self.train_root, episode.index, camera)
        actions, timestamps = read_episode(data_path, episode.length)
        rows = nearest_rows(timestamps, start, MODEL_FRAMES)
        action = torch.from_numpy(np.ascontiguousarray(actions[rows[:ACTION_STEPS]]))
        video = to_uint8(letterbox(decode_frames(video_path, rows), HEIGHT, WIDTH))
        key = f"{record.path}:ep{episode.index:06d}:{camera}:s{start:06d}"
        return cosmos_item(video, self.statistics.normalize(action), self.text_embedding, key)


class SqrtDatasetSampler(Sampler[int]):
    """데이터셋은 구간 수의 제곱근에 비례해, 그 안의 구간은 균등하게 뽑는다."""

    def __init__(self, dataset_ranges: Mapping[str, tuple[int, int]], *, num_samples: int, seed: int) -> None:
        bounds = [value for _, value in sorted(dataset_ranges.items())]
        if not bounds or any(stop <= start for start, stop in bounds):
            raise ValueError("데이터셋 구간이 비어 있다")
        self.starts = torch.tensor([start for start, _ in bounds])
        self.lengths = torch.tensor([stop - start for start, stop in bounds])
        weights = torch.sqrt(self.lengths.to(torch.float64))
        self.probabilities = weights / weights.sum()
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        groups = torch.multinomial(
            self.probabilities, self.num_samples, replacement=True, generator=generator
        )
        uniforms = torch.rand(self.num_samples, generator=generator, dtype=torch.float64)
        offsets = torch.floor(uniforms * self.lengths[groups].to(torch.float64)).to(torch.long)
        yield from (self.starts[groups] + offsets).tolist()
        # Cosmos trainer는 epoch을 알려주지 않는다. 여기서 올리지 않으면 같은 순서를 되풀이한다.
        self.epoch += 1


class WarpedNoiseDataset(Dataset[dict[str, Any]]):
    """미리 만든 warped noise가 있는 구간만 노이즈와 함께 내보낸다."""

    def __init__(self, base: RobotWindowDataset, flow_cache: str | Path) -> None:
        flow_cache = Path(flow_cache)
        self.base = base
        self.noise = np.load(flow_cache / "warped_noise.npy", mmap_mode="r")
        lines = (flow_cache / "index.jsonl").read_text(encoding="utf-8").splitlines()
        if len(lines) != len(self.noise):
            raise ValueError(f"index {len(lines)}행과 노이즈 {len(self.noise)}행이 다르다: {flow_cache}")
        first = {
            (record.path, episode.index, camera): (start, episode.starts)
            for (record, episode, camera), start in zip(base.blocks, base.starts, strict=True)
        }
        self.windows: list[int] = []
        for line in lines:
            row = json.loads(line)
            begin, count = first[(row["dataset_path"], row["episode_index"], row["camera_key"])]
            if not 0 <= row["start_index"] < count:
                raise ValueError(f"학습 데이터와 맞지 않는 구간이다: {row}")
            self.windows.append(begin + row["start_index"])

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        noise = torch.from_numpy(np.asarray(self.noise[index], dtype=np.float32))
        return {**self.base[self.windows[index]], "warped_noise": noise}


def build_loader(
    *,
    train_root: str = str(TRAIN_ROOT),
    action_statistics: str = str(ACTION_STATISTICS),
    text_embedding: str = str(TEXT_EMBEDDING),
    flow_cache: str | None = None,
    batch_size: int = 4,
    num_samples: int = 100_000,
    seed: int = 20260815,
    num_workers: int = 8,
    dataloaders: None = None,
    dataset: None = None,
    sampler: None = None,
) -> DataLoader:
    """학습 loader. `flow_cache`를 주면 warped noise가 있는 구간만 쓴다."""

    if any(value is not None for value in (dataloaders, dataset, sampler)):
        raise ValueError("Cosmos 기본 실험의 dataloader 설정이 비워지지 않았다")
    windows = RobotWindowDataset(train_root, action_statistics, text_embedding)
    if flow_cache is None:
        order = SqrtDatasetSampler(windows.dataset_ranges, num_samples=num_samples, seed=seed)
    else:
        windows = WarpedNoiseDataset(windows, flow_cache)
        order = RandomSampler(
            windows,
            replacement=True,
            num_samples=num_samples,
            generator=torch.Generator().manual_seed(seed),
        )
    return DataLoader(
        windows,
        batch_size=batch_size,
        sampler=order,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers else None,
        generator=torch.Generator().manual_seed(seed),
    )
