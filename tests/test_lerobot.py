"""합성 메타데이터로 데이터 탐색과 표본 추출 규칙을 확인한다."""

import json

import numpy as np
import pytest
import torch

from robot_world_model.data import SqrtDatasetSampler
from robot_world_model.lerobot import (
    allocate_by_sqrt,
    discover_datasets,
    letterbox,
    nearest_rows,
    reserved_episodes,
    start_count,
    to_uint8,
)


def write_dataset(root, name, lengths, fps=6, cameras=("image",)):
    meta = root / name / "meta"
    meta.mkdir(parents=True)
    features = {f"observation.images.{camera}": {"dtype": "video"} for camera in cameras}
    info = {
        "fps": fps,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {"action": {"dtype": "float32", "shape": [6]}, **features},
    }
    (meta / "info.json").write_text(json.dumps(info))
    rows = [json.dumps({"episode_index": i, "length": length}) for i, length in enumerate(lengths)]
    (meta / "episodes.jsonl").write_text("\n".join(rows) + "\n")


def test_discovery_skips_short_episodes_and_wrist_cameras(tmp_path):
    write_dataset(tmp_path, "someone/pick", [16, 17, 40], cameras=("image", "wrist"))
    (record,) = discover_datasets(tmp_path, frames=17)
    assert [(episode.index, episode.starts) for episode in record.episodes] == [(1, 1), (2, 24)]
    assert record.cameras == ("observation.images.image",)
    data, video = record.files(tmp_path, 1002, record.cameras[0])
    assert data.relative_to(tmp_path.resolve()).as_posix() == "someone/pick/data/chunk-001/episode_001002.parquet"
    assert video.name == "episode_001002.mp4"


def test_ten_fps_source_is_resampled_to_six():
    timestamps = np.arange(40) / 10
    rows = nearest_rows(timestamps, 3, 16)
    assert rows[0] == 3 and rows[3] == 8
    assert np.abs(timestamps[rows] - (0.3 + np.arange(16) / 6)).max() <= 0.05 + 1e-9
    assert start_count(40, 10, 16) == 15
    with pytest.raises(IndexError):
        nearest_rows(timestamps, 15, 16)


def test_letterbox_keeps_the_aspect_ratio():
    white = letterbox(np.full((1, 480, 640, 3), 255, dtype=np.uint8), 256, 320)
    assert white.shape == (3, 1, 256, 320)
    pixels = to_uint8(white)
    assert pixels[:, :, 8:248].eq(255).all()
    assert pixels[:, :, :8].eq(0).all() and pixels[:, :, 248:].eq(0).all()


def test_reserved_episodes_come_only_from_validation_owners(tmp_path):
    for owner in ("lirislab", "HITHY", "someone"):
        write_dataset(tmp_path, f"{owner}/task", [30] * 400)
    records = discover_datasets(tmp_path, frames=16)
    reserved = reserved_episodes(records)
    assert len(reserved) == 432
    assert {path for path, _ in reserved} == {"lirislab/task", "HITHY/task"}
    assert reserved == reserved_episodes(records)


def test_allocation_keeps_the_total(tmp_path):
    for index, count in enumerate((4, 25, 100)):
        write_dataset(tmp_path, f"owner/{index}", [30] * count)
    assert allocate_by_sqrt(discover_datasets(tmp_path, frames=16), 40) == [6, 12, 22]


def test_sampler_follows_square_root_weights_and_changes_each_epoch():
    sampler = SqrtDatasetSampler({"a": (0, 100), "b": (100, 10_100)}, num_samples=20_000, seed=0)
    first, second = torch.tensor(list(sampler)), torch.tensor(list(sampler))
    assert (first < 100).float().mean() == pytest.approx(1 / 11, abs=0.01)
    assert not torch.equal(first, second)
