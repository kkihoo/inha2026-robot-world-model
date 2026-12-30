"""README 그림을 만든다.

점수 차트와 흐름도: python assets/make_figures.py
비교 영상: python assets/make_figures.py --frames <폴더>
글꼴은 Malgun Gothic을 쓴다.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ASSETS = Path(__file__).resolve().parent
RESULTS = ASSETS.parent / "results"
BLUE, GREY = "#257de0", "#c9c9c9"
INK, MUTED, LINE, BOX = "#191919", "#666666", "#e5e5e5", "#f5f6f8"
CLIPS = (
    ("sample_000126", "레몬 집기"),
    ("sample_000000", "충전기 집기"),
    ("sample_000054", "물건 분류"),
)

plt.rcParams.update({"font.family": "Malgun Gothic", "svg.fonttype": "path", "axes.unicode_minus": False})


def canvas(width: int, height: int):
    """1단위가 1px인 흰 도화지. 글자 크기도 px로 읽힌다."""

    figure = plt.figure(figsize=(width / 72, height / 72), dpi=72, facecolor="white")
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, width), ylim=(height, 0))
    axes.axis("off")
    return figure, axes


def score_chart() -> None:
    """최종 모델의 학습 단계별 Public 점수를 막대로 그린다."""

    with open(RESULTS / "public_scores.csv", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    top, step, left, scale = 96, 52, 420, 2150
    bottom = top + step * len(rows)
    figure, axes = canvas(1200, bottom + 56)
    axes.text(36, 44, "학습 단계별 Public 점수", size=26, weight="bold", color=INK, va="center")
    axes.text(1164, 44, "낮을수록 좋음", size=20, color=MUTED, va="center", ha="right")
    for tick in (0, 0.1, 0.2, 0.3):
        axes.plot([left + tick * scale] * 2, [top - 6, bottom - 6], color=LINE, lw=1, zorder=0)
        axes.text(left + tick * scale, bottom + 16, f"{tick:.1f}", size=18, color=MUTED, ha="center", va="center")
    for index, row in enumerate(rows):
        y, score = top + step * index + 18, float(row["public_score"])
        weight = "bold" if index == len(rows) - 1 else "normal"
        axes.text(left - 14, y, row["label"], size=20, color=INK, va="center", ha="right", weight=weight)
        axes.add_patch(plt.Rectangle((left, y - 11), score * scale, 22, color=BLUE if index else GREY, lw=0))
        axes.text(left + score * scale + 10, y, row["public_score"], size=20, color=INK, va="center", weight=weight)
    figure.savefig(ASSETS / "public_scores.svg")
    plt.close(figure)


def flow_diagram() -> None:
    """학습 3단계와 추론 3단계를 두 줄로 그린다."""

    figure, axes = canvas(1200, 470)
    width, height, columns = 312, 124, (108, 474, 840)

    def box(column, y, title, lines, focus=False):
        x = columns[column]
        face, title_color, text_color = (BLUE, "white", "white") if focus else (BOX, INK, MUTED)
        axes.add_patch(
            FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=10", fc=face, lw=0)
        )
        axes.text(x + width / 2, y + 34, title, size=23, weight="bold", color=title_color, ha="center", va="center")
        for index, line in enumerate(lines):
            position = y + 70 + 28 * index
            axes.text(x + width / 2, position, line, size=19, color=text_color, ha="center", va="center")

    def arrow(points):
        for start, end in zip(points[:-2], points[1:-1]):
            axes.plot(*zip(start, end), color=MUTED, lw=2, solid_capstyle="round")
        style = {"arrowstyle": "-|>", "color": MUTED, "lw": 2, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 18}
        axes.annotate("", points[-1], points[-2], arrowprops=style)

    train, infer = 40, 292
    for y, name in ((train, "학습"), (infer, "추론")):
        axes.text(56, y + height / 2, name, size=24, weight="bold", color=INK, ha="center", va="center")
        for column in (0, 1):
            arrow([(columns[column] + width + 6, y + height / 2), (columns[column + 1] - 6, y + height / 2)])
    box(0, train, "기본 학습 100K", ("LoRA와 action 입력층", "FP32로 미세조정"))
    box(1, train, "warped noise +2K", ("움직임을 따라 옮긴", "노이즈로 학습"))
    box(2, train, "공동 학습 +10K", ("시점별 action adapter를", "붙여 함께 학습"))
    box(0, infer, "입력", ("첫 화면 1장", "관절 action 16개"))
    box(1, infer, "영상 생성", ("일반 노이즈, 20 step", "adapter는 끔"), focus=True)
    box(2, infer, "정적 배경 고정", ("움직이지 않는 곳은", "첫 화면으로 되돌림"))
    middle, right = columns[1] + width / 2, columns[2] + width / 2
    arrow([(right, train + height + 6), (right, 228), (middle, 228), (middle, infer - 6)])
    axes.text((middle + right) / 2, 210, "학습한 가중치", size=19, color=MUTED, ha="center", va="center")
    axes.text(right, 446, "출력: 512×320, 6 FPS, 16프레임", size=19, color=INK, ha="center", va="center")
    figure.savefig(ASSETS / "pipeline.svg")
    plt.close(figure)


def comparison_video(frames: Path) -> None:
    """실제 영상(위)과 생성 영상(아래)을 나란히 재생하는 WebP. 생성 화면의 검은 좌우 여백은 잘라 낸다."""

    width, height, left, top, gap = 384, 288, 76, 52, 10
    size = (left + (width + gap) * len(CLIPS), top + (height + gap) * 2)
    font = ImageFont.truetype("malgunbd.ttf", 25)
    pages = []
    for index in range(16):
        page = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(page)
        for column, (sample, title) in enumerate(CLIPS):
            x = left + column * (width + gap)
            draw.text((x + width / 2, top / 2), title, INK, font, anchor="mm")
            for row, source in enumerate(("gt", "gen")):
                with Image.open(frames / source / sample / f"{index:02d}.png") as image:
                    content = image.convert("RGB")
                if source == "gen":
                    content = content.crop((43, 0, 469, 320))
                page.paste(content.resize((width, height), Image.Resampling.LANCZOS), (x, top + row * (height + gap)))
        for row, name in enumerate(("실제", "생성")):
            draw.text((left / 2, top + row * (height + gap) + height / 2), name, INK, font, anchor="mm")
        pages.append(page)
    durations = [600] + [167] * 14 + [1000]  # 6 FPS, 처음과 끝은 잠시 멈춘다
    output = ASSETS / "real_vs_generated.webp"
    pages[0].save(output, save_all=True, append_images=pages[1:], duration=durations, loop=0, quality=86, method=6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, help="gt/<sample>/00.png~15.png과 gen/<sample>/00.png~15.png이 든 폴더")
    arguments = parser.parse_args()
    score_chart()
    flow_diagram()
    if arguments.frames:
        comparison_video(arguments.frames)
