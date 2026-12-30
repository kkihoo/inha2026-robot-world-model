"""학습 단계 5개의 Hydra 설정.

공개 Cosmos 체크포인트에서 시작해 다섯 단계를 차례로 거치며 총 112,000번 갱신한다.
Cosmos의 `scripts.train`이 이 파일을 `--config`로 받아 `make_config`를 부른다.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.imaginaire.lazy_config import LazyDict
from cosmos_predict2._src.predict2.action.configs.action_conditioned.config import Config
from cosmos_predict2._src.predict2.action.configs.action_conditioned.config import (
    make_config as make_cosmos_config,
)
from cosmos_predict2._src.predict2.action.models.action_conditioned_video2world_rectified_flow_model import (
    Video2WorldModelRectifiedFlowConfig,
)
from hydra.core.config_store import ConfigStore

from .data import build_loader
from .model import ActionWorldModel, JointConfig, JointModel, WarpedNoiseConfig, WarpedNoiseModel
from .paths import (
    ACTION_CHECKPOINT,
    ACTION_DIM,
    ACTION_STEPS,
    FLOW_CACHE,
    LATENT_FRAMES,
    TEMPORAL_COMPRESSION,
    checkpoint_path,
)

COSMOS_EXPERIMENT = (
    "/experiment/cosmos_predict2p5_2B_reason_embeddings_"
    "action_conditioned_rectified_flow_bridge_13frame_256x320"
)
NEVER = 10_000_000


def _model(model_class: type, config: object) -> dict:
    return dict(
        trainer=dict(distributed_parallelism="ddp"),
        model=L(model_class)(config=config, _recursive_=False),
    )


MODELS = {
    "action_world_model": _model(ActionWorldModel, Video2WorldModelRectifiedFlowConfig(fsdp_shard_size=1)),
    "warped_noise_model": _model(WarpedNoiseModel, WarpedNoiseConfig(fsdp_shard_size=1)),
    "joint_model": _model(JointModel, JointConfig(fsdp_shard_size=1)),
}

BASE = LazyDict(
    dict(
        defaults=[
            COSMOS_EXPERIMENT,
            {"override /model": "action_world_model"},
            {"override /data_train": "robot_windows"},
            {"override /data_val": "robot_windows"},
            {"override /optimizer": "adamw"},
            "_self_",
        ],
        job=dict(project="robot_world_model", group="train", name="", wandb_mode="disabled"),
        trainer=dict(
            max_iter=0,
            logging_iter=10,
            validation_iter=NEVER,
            run_validation=False,
            # NVIDIA 내부 패키지가 있어야 하는 기능이라 끈다.
            straggler_detection=dict(enabled=False),
            grad_accum_iter=1,
            callbacks=dict(
                every_n_sample_reg=dict(every_n=NEVER, save_s3=False),
                every_n_sample_ema=dict(every_n=NEVER, save_s3=False),
                heart_beat=dict(save_s3=False),
                iter_speed=dict(hit_thres=0, save_s3=False),
                device_monitor=dict(every_n=10, save_s3=False),
                wandb=dict(save_s3=False),
                wandb_10x=dict(save_s3=False),
                dataloader_speed=dict(save_s3=False),
            ),
        ),
        optimizer=dict(lr=5e-5, weight_decay=0.01, betas=[0.9, 0.95], eps=1e-8, fused=True),
        # 학습률은 고정이다. 주기가 끝나면 scheduler가 오류를 내므로 충분히 길게 둔다.
        scheduler=dict(f_max=[1.0], f_min=[1.0], warm_up_steps=[0], cycle_lengths=[NEVER]),
        checkpoint=dict(
            save_iter=0,
            load_path="",
            load_training_state=False,
            strict_resume=False,
            load_from_object_store=dict(enabled=False),
            save_to_object_store=dict(enabled=False),
        ),
        model_parallel=dict(context_parallel_size=1),
        model=dict(
            config=dict(
                fsdp_shard_size=1,
                use_lora=True,
                lora_rank=16,
                lora_alpha=16,
                lora_target_modules="q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2",
                init_lora_weights=True,
                use_dora=False,
                min_num_conditional_frames=1,
                max_num_conditional_frames=1,
                conditional_frames_probs=None,
                state_t=LATENT_FRAMES,
                resolution="256",
                ema=dict(enabled=True, rate=0.999),
                text_encoder_config=dict(compute_online=False),
                conditioner=dict(
                    text=dict(dropout_rate=0.0, use_empty_string=False),
                    use_video_condition=dict(dropout_rate=0.0),
                    action=dict(dropout_rate=0.0),
                ),
                net=dict(
                    action_dim=ACTION_DIM,
                    num_action_per_chunk=ACTION_STEPS,
                    temporal_compression_ratio=TEMPORAL_COMPRESSION,
                ),
            ),
        ),
        # Cosmos 기본 실험이 남긴 하위 설정을 비우고 배치 크기를 다시 정한다.
        dataloader_train=dict(
            batch_size=4,
            num_workers=8,
            seed=20260815,
            dataloaders=None,
            dataset=None,
            sampler=None,
        ),
    ),
    flags={"allow_objects": True},
)


def _stage(
    name: str,
    *,
    max_iter: int,
    save_iter: int,
    load_path: Path,
    resume: bool = False,
    model: str = "action_world_model",
    data: str = "robot_windows",
) -> LazyDict:
    config = deepcopy(BASE)
    config.defaults[1] = {"override /model": model}
    config.defaults[2] = {"override /data_train": data}
    config.job.name = name
    config.trainer.max_iter = max_iter
    config.trainer.callbacks.iter_speed.hit_thres = max_iter
    config.checkpoint.save_iter = save_iter
    config.checkpoint.load_path = str(load_path)
    # resume이면 optimizer와 iteration까지, 아니면 가중치만 이어받는다.
    config.checkpoint.load_training_state = resume
    config.checkpoint.strict_resume = resume
    return config


STAGES = {
    "base_30k": _stage("base_30k", max_iter=30_000, save_iter=2_000, load_path=ACTION_CHECKPOINT),
    "base_60k": _stage(
        "base_60k",
        max_iter=60_000,
        save_iter=2_000,
        load_path=checkpoint_path("base_30k", 30_000),
        resume=True,
    ),
    "base_100k": _stage(
        "base_100k",
        max_iter=100_000,
        save_iter=2_000,
        load_path=checkpoint_path("base_60k", 60_000),
        resume=True,
    ),
    "warped_2k": _stage(
        "warped_2k",
        max_iter=2_000,
        save_iter=1_000,
        load_path=checkpoint_path("base_100k", 100_000),
        model="warped_noise_model",
        data="warped_windows",
    ),
    "joint_10k": _stage(
        "joint_10k",
        max_iter=10_000,
        save_iter=1_000,
        load_path=checkpoint_path("warped_2k", 2_000),
        model="joint_model",
        data="warped_windows",
    ),
}


def make_config() -> Config:
    """Cosmos 기본 설정에 이 레포의 모델, 데이터, 학습 단계를 등록한다."""

    config = make_cosmos_config()
    store = ConfigStore.instance()
    loaders = {
        "robot_windows": L(build_loader)(),
        "warped_windows": L(build_loader)(flow_cache=str(FLOW_CACHE)),
    }
    for name, node in loaders.items():
        store.store(group="data_train", package="dataloader_train", name=name, node=node)
    store.store(group="data_val", package="dataloader_val", name="robot_windows", node=loaders["robot_windows"])
    for name, node in MODELS.items():
        store.store(group="model", package="_global_", name=name, node=node)
    for name, node in STAGES.items():
        store.store(group="experiment", package="_global_", name=name, node=node)
    return config
