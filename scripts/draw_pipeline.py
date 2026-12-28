"""
Draws Figure 1 (the pipeline diagram) used in the reports and slides.

    python scripts/draw_pipeline.py   ->  docs/figures/pipeline.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures" / "pipeline.png"
INK, SOFT = "#1d1d1b", "#5c5b57"
NEUTRAL = ("#f1f3f6", "#8a96a8")
ATTACK = ("#fde8e8", "#e34948")
DEFEND = ("#e3f6ee", "#1baf7a")
MODEL = ("#e6eefa", "#2a78d6")


def box(ax, x, y, w, h, title, note, colours):
    fill, edge = colours
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fill, edgecolor=edge, linewidth=1.6))
    ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.3, note, ha="center", va="center", fontsize=8.3, color=SOFT)


def arrow(ax, start, end, colour=SOFT, style="-|>", connection="arc3"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14,
                                 color=colour, linewidth=1.5, connectionstyle=connection))


def main() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 11.1)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    w, h = 1.75, 1.0
    top, bottom = 2.2, 0.45
    box(ax, 0.1, 1.3, w, h, "NSL-KDD data", "public dataset\nSHA-256 checked", NEUTRAL)
    box(ax, 2.35, top, w, h, "Training rows", "20,000 per run", NEUTRAL)
    box(ax, 4.6, top, w, h, "1. Attack", "flip some labels\n(random / targeted)", ATTACK)
    box(ax, 6.85, top, w, h, "2. Defence", "find and fix or\nremove bad labels", DEFEND)
    box(ax, 9.1, top, w, h, "3. Detector", "Random Forest or\nLogistic Regression", MODEL)
    box(ax, 4.6, bottom, 4.25, h, "Test rows (never poisoned)",
        "held-out 20% of KDDTrain+\nand KDDTest+ (has new attack types)", NEUTRAL)
    box(ax, 9.1, bottom, w, h, "4. Score", "recall, FPR, F1,\npoison found", MODEL)

    arrow(ax, (1.85, 2.0), (2.35, 2.55))
    arrow(ax, (1.85, 1.6), (4.6, 1.0), connection="arc3,rad=0.15")
    arrow(ax, (4.1, top + h / 2), (4.6, top + h / 2))
    arrow(ax, (6.35, top + h / 2), (6.85, top + h / 2))
    arrow(ax, (8.6, top + h / 2), (9.1, top + h / 2))
    arrow(ax, (8.85, bottom + h / 2), (9.1, bottom + h / 2))
    arrow(ax, (9.975, top), (9.975, bottom + h))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"  wrote {OUT}")


if __name__ == "__main__":
    main()
