"""경로와 고정값. 위치는 환경변수로만 바꾼다."""

from __future__ import annotations

import os
from pathlib import Path


def _path(variable: str, default: Path) -> Path:
    return Path(os.environ.get(variable, default)).expanduser().resolve()


REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = _path("RWM_WORK_ROOT", REPO_ROOT / "workspace")
DATA_ROOT = _path("RWM_DATA_ROOT", REPO_ROOT / "data")
TRAIN_ROOT = DATA_ROOT / "train"
EVAL_ROOT = DATA_ROOT / "eval"

COSMOS_ROOT = _path("COSMOS_SOURCE_ROOT", REPO_ROOT / "third_party" / "cosmos-predict2.5")
MODEL_ROOT = _path("COSMOS_MODEL_ROOT", WORK_ROOT / "pretrained")
HF_HOME = _path("HF_HOME", WORK_ROOT / "huggingface")
# 학습과 추론이 내려받은 tokenizer를 같은 cache에서 찾게 한다.
os.environ.setdefault("HF_HOME", str(HF_HOME))

MODEL_REPOSITORY = "nvidia/Cosmos-Predict2.5-2B"
MODEL_REVISION = "85f8ae7bfe8f5525c8d103429524dcf12f98bf7b"
TOKENIZER_REVISION = "f176dc95b4a70f53ce01c4b302851595e7322b00"
TOKENIZER_FILE = "tokenizer.pth"
ACTION_CHECKPOINT_FILE = "robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt"
TEXT_EMBEDDING_FILE = "robot/action-cond/cr1_empty_string_text_embeddings.pt"

ACTION_CHECKPOINT = MODEL_ROOT / ACTION_CHECKPOINT_FILE
TEXT_EMBEDDING = MODEL_ROOT / TEXT_EMBEDDING_FILE
ACTION_STATISTICS = WORK_ROOT / "action_statistics.json"
FLOW_CACHE = WORK_ROOT / "flow_cache"
OUTPUT_ROOT = WORK_ROOT / "outputs"

ACTION_DIM = 6
ACTION_STEPS = 16
# VAE가 시간축을 4배로 압축해 1 + 4k 프레임만 받는다. 16프레임을 얻으려면 17프레임으로 학습한다.
MODEL_FRAMES = 17
TEMPORAL_COMPRESSION = 4
LATENT_FRAMES = 1 + ACTION_STEPS // TEMPORAL_COMPRESSION
LATENT_CHANNELS = 16
FPS = 6
HEIGHT, WIDTH = 256, 320


def checkpoint_path(stage: str, iteration: int) -> Path:
    """학습 단계가 저장한 체크포인트 폴더."""

    return (
        OUTPUT_ROOT / "robot_world_model" / "train" / stage / "checkpoints" / f"iter_{iteration:09d}"
    )
