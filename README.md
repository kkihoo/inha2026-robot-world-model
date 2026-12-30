# 로봇팔의 다음 2.7초를 영상으로 그리는 모델

로봇팔이 찍힌 사진 1장과 관절 명령 16개를 받아, 팔이 그 명령대로 움직이는 짧은 영상을 만든다.

2026 INHA AI Challenge **우수상**(대학원생 트랙 4위)

<img src="assets/real_vs_generated.webp" width="100%" alt="로봇팔 작업 세 가지의 실제 영상과 생성 영상 비교. 위가 실제, 아래가 생성">

*위는 실제 영상, 아래는 첫 화면과 관절 명령만 받아 모델이 만든 영상. 학습 데이터의 장면이며, 대회 후 다시 학습한 모델의 결과다.*

## 문제

| 항목 | 내용 |
|---|---|
| 입력 | 첫 화면 1장(640×480), action(관절 6개의 목표값) 16개 |
| 출력 | 512×320, 6 FPS, 16프레임 영상. 평가 표본 216개 |
| 데이터 | SO-100 로봇팔을 여러 사람이 찍은 공개 데이터셋 128개, 에피소드 11,132개 |
| 점수 | 프레임 특징 30%, 영상 전체 특징 30%, action 반영 정도 40%. 낮을수록 좋다 |

화면이 그럴듯해도 팔이 명령과 다르게 움직이면 점수가 나빠진다. RTX PRO 6000(96GB) 1장으로 학습은 4일, 추론은 1시간 안에 끝나야 한다.

## 접근 방법

NVIDIA의 영상 생성 모델 Cosmos-Predict2.5-2B를 로봇팔 데이터로 미세조정했다. 100K는 학습 100,000회를 뜻하며, 세 단계를 합쳐 112,000회 학습했다.

<img src="assets/pipeline.svg" width="100%" alt="학습 3단계와 추론 3단계 흐름도">

| 핵심 아이디어 | 왜 필요했나 | 무엇을 했나 |
|---|---|---|
| FP32 학습<br>[model.py](src/robot_world_model/model.py) | bf16 정밀도에서는 작은 갱신이 반올림으로 사라질 수 있다. | 학습하는 LoRA와 action 입력층만 FP32로 두었다. |
| 움직임을 따라가는 노이즈<br>[warped_noise.py](src/robot_world_model/warped_noise.py) | 프레임마다 독립인 노이즈에는 움직임 정보가 없다. | optical flow(화면 속 이동량)를 따라 옮긴 노이즈로 이어서 학습했다. 추론은 일반 노이즈로 시작한다. |
| 시점별 action adapter<br>[action_adapter.py](src/robot_world_model/action_adapter.py) | 각 action이 자기 시점의 화면에 닿아야 한다. | 시점을 맞춰 잇는 층을 붙여 함께 학습했다. 추론에서는 끄는 편이 점수가 좋아 끄고 제출했다. |
| 정적 배경 고정<br>[postprocess.py](src/robot_world_model/postprocess.py) | 생성 영상은 움직이지 않는 배경도 조금씩 흔들린다. | 아직 움직이지 않은 영역은 첫 화면의 값으로 되돌렸다. |

## 결과

<img src="assets/public_scores.svg" width="100%" alt="학습 단계가 늘수록 Public 점수가 0.2480에서 0.1964로 낮아진 이력">

최종 점수는 Private **0.2147**, Public 0.1964다. 팔이 빠르게 움직이거나 천처럼 모양이 변하는 물체에서는 형태가 번지는 한계가 있다.

## 코드 구성

```text
src/robot_world_model/  데이터, 학습 모델과 설정, 노이즈, 후처리, 추론
scripts/                내려받기, 전처리, 학습, 추론 실행 파일
tests/                  합성 입력으로 도는 CPU 테스트
```

## 실행

대회 데이터를 `data/train`과 `data/eval`에 넣어야 한다. CUDA 12.8 GPU, [uv](https://docs.astral.sh/uv/), Python 3.10, Cosmos-Predict2.5 v1.5.1이 필요하다.

```bash
git clone --branch v1.5.1 https://github.com/nvidia-cosmos/cosmos-predict2.5 third_party/cosmos-predict2.5
(cd third_party/cosmos-predict2.5 && uv python install && uv sync --extra=cu128)
source third_party/cosmos-predict2.5/.venv/bin/activate
uv pip install --no-deps -e .

hf auth login                       # 먼저 모델 페이지에서 NVIDIA 라이선스에 동의
python scripts/download_assets.py   # 공개 가중치
python scripts/prepare_data.py      # action 통계, warped noise
for stage in base_30k base_60k base_100k warped_2k joint_10k; do python scripts/train.py $stage || break; done
python scripts/infer.py             # 20 step, adapter 끔
```

RTX A6000(48GB) 1장으로 학습했다. GPU 없이 돌아가는 테스트는 `pip install -e ".[dev]" && pytest`로 실행한다.

## 참고

- 대회 데이터와 학습된 가중치는 넣지 않았다. 원본 가중치가 남아 있지 않고 정리하면서 학습 표본의 순서와 일부 구간이 달라져, 다시 학습하면 제출 점수와 다를 수 있다.
- 비교 영상의 장면: `lirislab/lemon_into_bowl`, `DorayakiLin/so100_pick_charger_on_tissue`, `dragon-95/so100_sorting_3` (Apache-2.0)
- 기반 모델: [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5) (코드 Apache-2.0, 가중치 NVIDIA Open Model License)
- 노이즈 이동 방법: [Go-with-the-Flow](https://arxiv.org/abs/2501.08331)
