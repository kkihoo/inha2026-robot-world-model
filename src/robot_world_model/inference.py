"""평가 입력(첫 프레임 1장, action 16개)에서 16프레임 영상을 만든다."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from .data import cosmos_item, load_text_embedding
from .lerobot import ActionStatistics, letterbox, to_uint8
from .paths import (
    ACTION_DIM,
    ACTION_STATISTICS,
    ACTION_STEPS,
    EVAL_ROOT,
    FPS,
    HEIGHT,
    MODEL_FRAMES,
    WIDTH,
)
from .postprocess import static_anchor, to_delivery

SAMPLES = 216
BASE_SEED = 20260809
SAMPLING_STEPS = 20
TIMESTEP_SHIFT = 5.0


def load_model(checkpoint: Path, stage: str = "joint_10k", adapter_scale: float = 0.0) -> torch.nn.Module:
    """학습 체크포인트를 읽어 추론용 모델을 만든다. EMA가 아닌 일반 가중치를 쓴다."""

    from cosmos_predict2._src.imaginaire.lazy_config import instantiate
    from cosmos_predict2._src.imaginaire.utils import misc
    from cosmos_predict2._src.imaginaire.utils.config_helper import override
    from cosmos_predict2._src.predict2.checkpointer.dcp import (
        DefaultLoadPlanner,
        ModelWrapper,
        dcp_load_state_dict,
    )
    from torch.distributed.checkpoint import FileSystemReader

    from .config import make_config

    config = override(make_config(), ["--", f"experiment={stage}"])
    config.checkpoint.load_path = str(checkpoint)
    config.model.config.ema.enabled = False
    config.validate()
    config.freeze()
    misc.set_random_seed(seed=BASE_SEED, by_rank=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True

    model = instantiate(config.model).to("cuda")
    model.on_train_start()
    wrapper = ModelWrapper(model, load_ema_to_reg=False)
    state = wrapper.state_dict()
    # 빠진 key가 있으면 초기값으로 추론하지 않고 멈춘다.
    dcp_load_state_dict(
        state, FileSystemReader(str(checkpoint / "model")), DefaultLoadPlanner(allow_partial_load=False)
    )
    wrapper.load_state_dict(state)
    model.eval().requires_grad_(False)
    model.net.to(dtype=torch.bfloat16)
    if hasattr(model.net, "action_adapter"):
        model.net.action_adapter.output_scale = adapter_scale
    return model


def load_eval_item(
    index: int, statistics: ActionStatistics, text_embedding: Tensor, root: Path = EVAL_ROOT
) -> tuple[dict[str, Any], Tensor]:
    """평가 표본과, 제출 규격으로 맞춘 첫 프레임 `[3,1,320,512]`."""

    name = f"sample_{index:06d}"
    with Image.open(root / "images" / f"{name}.png") as image:
        frame = np.array(image.convert("RGB"), dtype=np.uint8)
    action = np.load(root / "actions" / f"{name}.npy", allow_pickle=False)
    if frame.shape != (480, 640, 3):
        raise ValueError(f"{name}: 이미지 모양이 다르다 {frame.shape}")
    if action.shape != (ACTION_STEPS, ACTION_DIM) or not np.isfinite(action).all():
        raise ValueError(f"{name}: action이 유한한 [16,6]이 아니다 {action.shape}")
    # 모델은 첫 프레임만 조건으로 쓴다. 나머지 자리는 같은 프레임으로 채운다.
    video = to_uint8(letterbox(np.repeat(frame[None], MODEL_FRAMES, axis=0), HEIGHT, WIDTH))
    normalized = statistics.normalize(torch.from_numpy(action.astype(np.float32)))
    return cosmos_item(video, normalized, text_embedding, name), letterbox(frame[None], 320, 512)


@torch.no_grad()
def generate(model: torch.nn.Module, item: dict[str, Any], *, seed: int, steps: int = SAMPLING_STEPS) -> Tensor:
    """rectified flow를 UniPC로 풀어 `[1,3,16,256,320]` 영상을 만든다.

    샘플링 순서는 Cosmos-Predict2.5(Apache-2.0)의 `generate_samples_from_batch`를 따른다.
    """

    from cosmos_predict2._src.imaginaire.utils import misc
    from cosmos_predict2._src.predict2.conditioner import DataType
    from torch.utils.data import default_collate

    batch = default_collate([item])
    batch["num_conditional_frames"] = 1
    for key, value in batch.items():
        if isinstance(value, Tensor):
            batch[key] = value.cuda().to(torch.bfloat16) if value.is_floating_point() else value.cuda()

    model._normalize_video_databatch_inplace(batch)
    model._augment_image_dim_inplace(batch)
    _, clean_latent, condition = model.get_data_and_condition(batch)
    condition = condition.edit_data_type(DataType.VIDEO)
    _, condition, _, _ = model.broadcast_split_for_model_parallelsim(clean_latent, condition, None, None)

    device = model.tensor_kwargs["device"]
    noise = misc.arch_invariant_rand((1, *clean_latent.shape[1:]), torch.float32, device, seed).contiguous()
    generator = torch.Generator(device=device).manual_seed(seed)
    model.sample_scheduler.set_timesteps(
        steps,
        device=device,
        shift=TIMESTEP_SHIFT,
        use_kerras_sigma=model.config.use_kerras_sigma_at_inference,
    )
    latents = noise
    for timestep in model.sample_scheduler.timesteps:
        velocity = model.denoise(noise, latents, timestep.reshape(1, 1), condition)
        latents = model.sample_scheduler.step(
            velocity.unsqueeze(0), timestep, latents.unsqueeze(0), return_dict=False, generator=generator
        )[0].squeeze(0)
    video = model.decode(latents).float().clamp(-1.0, 1.0)[:, :, :ACTION_STEPS]
    if video.shape != (1, 3, ACTION_STEPS, HEIGHT, WIDTH):
        raise RuntimeError(f"생성 영상의 모양이 다르다: {tuple(video.shape)}")
    video[:, :, :1] = batch["video"][:, :, :1].float().clamp(-1.0, 1.0)
    return video


def write_mp4(path: Path, frames: np.ndarray) -> None:
    """RGB uint8 `[T,H,W,3]`를 6 FPS H.264로 저장한다."""

    import av

    temporary = path.with_name(f".{path.name}")
    with av.open(str(temporary), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "medium"}
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())
    os.replace(temporary, path)


def render_all(checkpoint: Path, output: Path, *, steps: int = SAMPLING_STEPS, adapter_scale: float = 0.0) -> None:
    """평가 표본 216개의 영상을 `output`에 저장한다."""

    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("sample_*.mp4")):
        raise FileExistsError(f"이미 만든 영상이 있다: {output}")
    statistics = ActionStatistics.load(ACTION_STATISTICS)
    text_embedding = load_text_embedding()
    model = load_model(checkpoint, adapter_scale=adapter_scale)
    for index in range(SAMPLES):
        item, first_frame = load_eval_item(index, statistics, text_embedding)
        video = generate(model, item, seed=BASE_SEED + index, steps=steps)
        observed = item["video"][:, :1].unsqueeze(0).cuda().float() / 127.5 - 1.0
        delivered = to_delivery(static_anchor(video, observed), first_frame.cuda())
        frames = to_uint8(delivered[0]).permute(1, 2, 3, 0).cpu().numpy()
        write_mp4(output / f"sample_{index:06d}.mp4", frames)
        print(f"{index + 1}/{SAMPLES}", flush=True)
