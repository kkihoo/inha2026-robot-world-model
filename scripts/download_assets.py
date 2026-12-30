"""Cosmos-Predict2.5 action 조건 가중치, 빈 문장 임베딩, tokenizer를 받는다."""

from huggingface_hub import hf_hub_download

from robot_world_model import paths


def main() -> None:
    for name in (paths.ACTION_CHECKPOINT_FILE, paths.TEXT_EMBEDDING_FILE):
        print(
            hf_hub_download(
                paths.MODEL_REPOSITORY, name, revision=paths.MODEL_REVISION, local_dir=paths.MODEL_ROOT
            )
        )
    # tokenizer는 Cosmos가 모델을 만들 때 HF cache에서 직접 찾는다.
    print(
        hf_hub_download(
            paths.MODEL_REPOSITORY,
            paths.TOKENIZER_FILE,
            revision=paths.TOKENIZER_REVISION,
            cache_dir=paths.HF_HOME / "hub",
        )
    )


if __name__ == "__main__":
    main()
