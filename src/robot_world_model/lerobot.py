"""LeRobot 형식의 SO-100 데이터 탐색, action 통계, 프레임 정렬, letterbox."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .paths import ACTION_DIM, ACTION_STEPS, FPS

# 고정 시점 카메라만 쓴다. 손목이나 그리퍼 카메라는 평가 입력과 시점이 다르다.
EXCLUDED_CAMERAS = ("wrist", "gripper", "arm")

# 검증용으로 따로 둔 기여자. 이 목록에서 고른 에피소드는 warped noise 학습에서 제외한다.
VALIDATION_OWNERS = {
    "primary": frozenset(
        "lirislab dragon-95 ganker5 Loki0929 pietroom frk2 vladfatu triton7777 "
        "Jiangeng DorayakiLin aimihat".split()
    ),
    "audit": frozenset(
        "HITHY bensprenger sihyun77 isadev sixpigs1 weiye11 nbaron99 liuhuanjim013 "
        "ad330 LemonadeDai Ityl aractingi".split()
    ),
}
VALIDATION_SEED = "20260801"
VALIDATION_CLIPS = 216
HOLDOUT_SALT = "episode-holdout-20260812"
HOLDOUT_FRACTION = 0.15


@dataclass(frozen=True)
class Episode:
    index: int
    length: int
    starts: int


@dataclass(frozen=True)
class DatasetRecord:
    path: str
    fps: int
    chunks_size: int
    data_path: str
    video_path: str
    cameras: tuple[str, ...]
    episodes: tuple[Episode, ...]

    @property
    def owner(self) -> str:
        return self.path.split("/", 1)[0]

    def files(self, root: Path, episode: int, camera: str) -> tuple[Path, Path]:
        """에피소드의 parquet과 영상 경로."""

        fields = dict(
            episode_index=episode,
            episode_chunk=episode // self.chunks_size,
            chunk_index=episode // self.chunks_size,
            file_index=episode,
            video_key=camera,
        )
        base = root / self.path
        paths = [(base / name.format(**fields)).resolve() for name in (self.data_path, self.video_path)]
        for path in paths:
            if root.resolve() not in path.parents:
                raise ValueError(f"메타데이터 경로가 학습 폴더를 벗어난다: {path}")
        return paths[0], paths[1]


def fixed_cameras(features: dict) -> tuple[str, ...]:
    """영상 feature 중 고정 시점 카메라만 고른다."""

    cameras = sorted(key for key, value in features.items() if value.get("dtype") == "video")
    selected = tuple(
        key
        for key in cameras
        if not any(part in key.removeprefix("observation.").lower() for part in EXCLUDED_CAMERAS)
    )
    if not selected:
        raise ValueError(f"고정 시점 카메라가 없다: {cameras}")
    return selected


def start_count(length: int, source_fps: int, frames: int) -> int:
    """6 FPS로 `frames`장을 온전히 뽑을 수 있는 시작 위치의 수."""

    return max(0, length - math.ceil((frames - 1) * source_fps / FPS))


def discover_datasets(root: Path, frames: int) -> list[DatasetRecord]:
    """`root/<기여자>/<데이터셋>`을 훑어 학습에 쓸 수 있는 에피소드를 모은다."""

    records = []
    for info_path in sorted(root.glob("*/*/meta/info.json")):
        info = json.loads(info_path.read_text(encoding="utf-8"))
        shape = info["features"]["action"]["shape"]
        if shape != [ACTION_DIM]:
            raise ValueError(f"action이 {ACTION_DIM}차원이 아니다: {info_path} {shape}")
        fps = int(info["fps"])
        episodes = []
        for line in (info_path.parent / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            length = int(row["length"])
            starts = start_count(length, fps, frames)
            if starts:
                episodes.append(Episode(int(row["episode_index"]), length, starts))
        if episodes:
            records.append(
                DatasetRecord(
                    path=info_path.parent.parent.relative_to(root).as_posix(),
                    fps=fps,
                    chunks_size=int(info.get("chunks_size", 1000)),
                    data_path=str(info["data_path"]),
                    video_path=str(info["video_path"]),
                    cameras=fixed_cameras(info["features"]),
                    episodes=tuple(sorted(episodes, key=lambda item: item.index)),
                )
            )
    if not records:
        raise ValueError(f"사용할 수 있는 데이터셋이 없다: {root}")
    return sorted(records, key=lambda record: record.path)


@dataclass(frozen=True)
class ActionStatistics:
    """관절별 평균과 표준편차."""

    count: int
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.mean) != ACTION_DIM or len(self.std) != ACTION_DIM:
            raise ValueError(f"action 통계는 {ACTION_DIM}축이어야 한다")
        if not np.isfinite([*self.mean, *self.std]).all() or min(self.std) <= 0:
            raise ValueError("action 통계가 유한한 양의 표준편차를 갖지 않는다")

    def normalize(self, actions: Tensor) -> Tensor:
        return (actions - actions.new_tensor(self.mean)) / actions.new_tensor(self.std).clamp_min(1e-6)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ActionStatistics:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(int(value["count"]), tuple(value["mean"]), tuple(value["std"]))


def compute_action_statistics(root: Path) -> ActionStatistics:
    """16프레임을 뽑을 수 있는 모든 학습 에피소드에서 action 통계를 구한다."""

    import pandas as pd

    count = 0
    total = np.zeros(ACTION_DIM, dtype=np.float64)
    total_squared = np.zeros(ACTION_DIM, dtype=np.float64)
    for record in discover_datasets(root, ACTION_STEPS):
        for episode in record.episodes:
            path, _ = record.files(root, episode.index, record.cameras[0])
            table = pd.read_parquet(path, columns=["action"])
            actions = np.stack(table["action"].to_numpy()).astype(np.float64, copy=False)
            if actions.shape != (episode.length, ACTION_DIM) or not np.isfinite(actions).all():
                raise ValueError(f"action 표가 메타데이터와 다르다: {path} {actions.shape}")
            count += len(actions)
            total += actions.sum(axis=0)
            total_squared += np.square(actions).sum(axis=0)
    mean = total / count
    std = np.sqrt(np.maximum(total_squared / count - np.square(mean), 1e-12))
    return ActionStatistics(count, tuple(map(float, mean)), tuple(map(float, std)))


def read_episode(path: Path, expected_length: int) -> tuple[np.ndarray, np.ndarray]:
    """에피소드의 action `[T,6]`과 timestamp `[T]`."""

    import pandas as pd

    table = pd.read_parquet(path, columns=["action", "timestamp"])
    actions = np.stack(table["action"].to_numpy()).astype(np.float32, copy=False)
    if actions.shape != (expected_length, ACTION_DIM):
        raise ValueError(f"action 표가 메타데이터와 다르다: {path} {actions.shape}")
    return actions, table["timestamp"].to_numpy(dtype=np.float64, copy=True)


def nearest_rows(timestamps: np.ndarray, start: int, frames: int) -> np.ndarray:
    """`start` 행부터 6 FPS 격자에 가장 가까운 행 번호. 같은 거리면 앞 행을 고른다."""

    if np.any(~np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamp는 유한하고 단조 증가해야 한다")
    targets = timestamps[start] + np.arange(frames, dtype=np.float64) / FPS
    if targets[-1] > timestamps[-1] + 1e-7:
        raise IndexError(f"clip 끝 {targets[-1]:.3f}s가 에피소드 끝 {timestamps[-1]:.3f}s를 넘는다")
    right = np.clip(np.searchsorted(timestamps, targets, side="left"), 0, timestamps.size - 1)
    left = np.maximum(right - 1, 0)
    choose_left = np.abs(targets - timestamps[left]) <= np.abs(timestamps[right] - targets)
    return np.where(choose_left, left, right).astype(np.int64)


def decode_frames(path: Path, rows: Sequence[int]) -> np.ndarray:
    """영상에서 지정한 프레임만 RGB uint8 `[T,H,W,3]`로 읽는다."""

    import av

    wanted = set(int(row) for row in rows)
    decoded: dict[int, np.ndarray] = {}
    with av.open(str(path), mode="r") as container:
        for index, frame in enumerate(container.decode(container.streams.video[0])):
            if index in wanted:
                decoded[index] = frame.to_ndarray(format="rgb24")
                if len(decoded) == len(wanted):
                    break
    if len(decoded) != len(wanted):
        raise IndexError(f"영상에 없는 프레임을 요청했다: {path} {sorted(wanted - set(decoded))[:8]}")
    return np.stack([decoded[int(row)] for row in rows])


def letterbox(video: np.ndarray, height: int, width: int) -> Tensor:
    """종횡비를 유지해 검은 여백으로 채운다. uint8 `[T,H,W,3]`에서 `[3,T,h,w]`, 범위 [-1,1]."""

    if video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8:
        raise ValueError(f"RGB uint8 [T,H,W,3]이 필요하다: {video.dtype} {video.shape}")
    value = torch.from_numpy(np.ascontiguousarray(video)).float().permute(0, 3, 1, 2) / 255.0
    scale = min(height / value.shape[2], width / value.shape[3])
    inner_height = max(1, round(value.shape[2] * scale))
    inner_width = max(1, round(value.shape[3] * scale))
    value = F.interpolate(value, size=(inner_height, inner_width), mode="bilinear", align_corners=False)
    top, left = (height - inner_height) // 2, (width - inner_width) // 2
    value = F.pad(
        value, (left, width - inner_width - left, top, height - inner_height - top), value=0.0
    )
    return ((value - 0.5) * 2.0).permute(1, 0, 2, 3).contiguous()


def to_uint8(video: Tensor) -> Tensor:
    """[-1,1] 영상을 uint8로 바꾼다."""

    return ((video + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)


def allocate_by_sqrt(records: Sequence[DatasetRecord], total: int, minimum: int = 2) -> list[int]:
    """에피소드 수의 제곱근에 비례해 `total`개를 나눈다(최대 잔여법)."""

    remaining = total - minimum * len(records)
    if not records or remaining < 0:
        raise ValueError(f"{len(records)}개 데이터셋에 {total}개를 나눌 수 없다")
    weights = [math.sqrt(len(record.episodes)) for record in records]
    weight_sum = sum(weights)
    quotas = [remaining * weight / weight_sum for weight in weights]
    counts = [minimum + math.floor(quota) for quota in quotas]
    by_remainder = sorted(
        range(len(records)),
        key=lambda i: (-(quotas[i] - math.floor(quotas[i])), records[i].path),
    )
    for index in by_remainder[: total - sum(counts)]:
        counts[index] += 1
    return counts


def reserved_episodes(records: Sequence[DatasetRecord]) -> frozenset[tuple[str, int]]:
    """검증 clip이 들어 있는 에피소드. `records`는 16프레임 기준으로 찾은 목록이어야 한다."""

    reserved = set()
    for owners in VALIDATION_OWNERS.values():
        group = sorted((r for r in records if r.owner in owners), key=lambda r: r.path)
        for record, count in zip(group, allocate_by_sqrt(group, VALIDATION_CLIPS), strict=True):
            ranked = sorted(
                (episode.index for episode in record.episodes),
                key=lambda i: (
                    hashlib.sha256(f"{VALIDATION_SEED}|{record.path}|{i}".encode()).digest(),
                    i,
                ),
            )
            reserved.update((record.path, index) for index in ranked[:count])
    return frozenset(reserved)


def held_out(path: str, episode: int) -> bool:
    """데이터셋마다 에피소드의 약 15%를 고정적으로 떼어 둔다."""

    digest = hashlib.sha256(f"{HOLDOUT_SALT}|episode|{path}|{episode}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64) < HOLDOUT_FRACTION
