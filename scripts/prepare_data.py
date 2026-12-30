"""action 통계와 warped noise를 학습 데이터에서 만든다."""

from robot_world_model import paths
from robot_world_model.flow_cache import build_flow_cache
from robot_world_model.lerobot import compute_action_statistics


def main() -> None:
    statistics = compute_action_statistics(paths.TRAIN_ROOT)
    statistics.save(paths.ACTION_STATISTICS)
    print(f"action {statistics.count:,}행 -> {paths.ACTION_STATISTICS}")
    windows = build_flow_cache(paths.TRAIN_ROOT, paths.FLOW_CACHE)
    print(f"warped noise {windows:,}개 -> {paths.FLOW_CACHE}")


if __name__ == "__main__":
    main()
