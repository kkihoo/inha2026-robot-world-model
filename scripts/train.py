"""학습 단계 하나를 Cosmos trainer로 실행한다.

단계 순서: base_30k, base_60k, base_100k, warped_2k, joint_10k
"""

import argparse
import os
import subprocess
import sys

from robot_world_model import paths

STAGES = ("base_30k", "base_60k", "base_100k", "warped_2k", "joint_10k")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--master-port", type=int, default=12437)
    arguments = parser.parse_args()

    for path in (paths.ACTION_CHECKPOINT, paths.TEXT_EMBEDDING, paths.ACTION_STATISTICS):
        if not path.is_file():
            raise FileNotFoundError(path)

    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(paths.REPO_ROOT / "src"), str(paths.COSMOS_ROOT)]),
        "RWM_WORK_ROOT": str(paths.WORK_ROOT),
        "RWM_DATA_ROOT": str(paths.DATA_ROOT),
        "COSMOS_MODEL_ROOT": str(paths.MODEL_ROOT),
        "HF_HOME": str(paths.HF_HOME),
        "IMAGINAIRE_OUTPUT_ROOT": str(paths.OUTPUT_ROOT),
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=1",
        f"--master_port={arguments.master_port}",
        "-m",
        "scripts.train",
        "--config=robot_world_model/config.py",
        "--",
        f"experiment={arguments.stage}",
    ]
    return subprocess.run(command, cwd=paths.COSMOS_ROOT, env=environment).returncode


if __name__ == "__main__":
    raise SystemExit(main())
