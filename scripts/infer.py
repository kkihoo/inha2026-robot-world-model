"""평가 표본 216개의 제출 영상을 만든다. 기본값이 최종 제출 설정이다."""

import argparse
from pathlib import Path

from robot_world_model import paths
from robot_world_model.inference import SAMPLING_STEPS, render_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=paths.checkpoint_path("joint_10k", 10_000))
    parser.add_argument("--output", type=Path, default=paths.WORK_ROOT / "videos")
    parser.add_argument("--steps", type=int, default=SAMPLING_STEPS)
    parser.add_argument("--adapter-scale", type=float, default=0.0)
    arguments = parser.parse_args()
    render_all(
        arguments.checkpoint, arguments.output, steps=arguments.steps, adapter_scale=arguments.adapter_scale
    )


if __name__ == "__main__":
    main()
