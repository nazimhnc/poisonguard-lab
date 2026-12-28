"""
Step 7: the CHARTS. Turns results/summary.csv into the pictures used in the
report and the slides.

Run it:  python -m poisonguard.charts            (reads results/summary.csv)
         python -m poisonguard.charts --quick    (reads results/quick/summary.csv)

Colour rule: each defence keeps the same colour in every chart, and every line
is also labelled with its name, so nobody has to rely on colour alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from poisonguard import config  # noqa: E402
from poisonguard.attacks import ATTACK_NAMES  # noqa: E402

# Colour-blind-safe palette, used in a fixed order.
DEFENSE_STYLE = {
    "none":           {"color": "#2a78d6", "label": "No defence", "marker": "o"},
    "knn_relabel":    {"color": "#eb6834", "label": "Ask the neighbours", "marker": "s"},
    "cv_filter":      {"color": "#1baf7a", "label": "Second opinion", "marker": "D"},
    "outlier_filter": {"color": "#eda100", "label": "Remove the weird ones", "marker": "^"},
}
INK, INK_SOFT, GRID = "#1d1d1b", "#5c5b57", "#e6e5e1"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_SOFT, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def _spread_labels(values: list[float], min_gap: float, top: float) -> list[float]:
    """Nudge label heights apart so line-end labels never sit on top of each other,
    and never above the top of the chart."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for previous, current in zip(order, order[1:]):  # push up to make room
        if placed[current] - placed[previous] < min_gap:
            placed[current] = placed[previous] + min_gap
    placed[order[-1]] = min(placed[order[-1]], top)  # then pull down from the top
    for above, below in zip(order[::-1], order[::-1][1:]):
        placed[below] = min(placed[below], placed[above] - min_gap)
    return placed


def _line_panel(ax, data: pd.DataFrame, metric: str, defenses: list[str],
                linestyle: str = "-", label_suffix: str = "", label_ends: bool = True) -> None:
    """Draw one line per defence (mean over seeds, with a band for +-1 std)."""
    ends = []
    for defense in defenses:
        part = data[data.defense == defense].sort_values("rate")
        if part.empty:
            continue
        style = DEFENSE_STYLE[defense]
        x = part.rate * 100
        mean = part[f"{metric}_mean"] * 100
        std = part[f"{metric}_std"].fillna(0) * 100
        ax.fill_between(x, mean - std, mean + std, color=style["color"], alpha=0.12, linewidth=0)
        ax.plot(x, mean, linestyle, color=style["color"], linewidth=2, marker=style["marker"],
                markersize=6, markeredgecolor="white", markeredgewidth=1.2,
                label=style["label"] + label_suffix)
        ends.append((float(x.iloc[-1]), float(mean.iloc[-1]), style["label"] + label_suffix))

    if label_ends and ends:
        low, high = ax.get_ylim()
        heights = _spread_labels([e[1] for e in ends], min_gap=(high - low) * 0.06, top=high)
        x_low, x_high = ax.get_xlim()
        nudge = (x_high - x_low) * 0.05
        for (x_end, y_end, text), y_text in zip(ends, heights):
            moved = abs(y_text - y_end) > (high - low) * 0.015
            ax.annotate(text, xy=(x_end, y_end), xytext=(x_end + nudge, y_text), textcoords="data",
                        va="center", fontsize=8.5, color=INK_SOFT, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="#b9b8b2", linewidth=0.8,
                                        shrinkA=2, shrinkB=4) if moved else None)


def _two_panel(summary: pd.DataFrame, metric: str, title: str, ylabel: str, out: Path,
               defenses: list[str], ylim: tuple[float, float] | None = None) -> None:
    """Left panel = random flip, right panel = targeted flip."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, attack in zip(axes, config.ATTACKS):
        part = summary[summary.attack == attack]
        if ylim:
            ax.set_ylim(*ylim)
        _line_panel(ax, part, metric, defenses)
        ax.set_title(ATTACK_NAMES[attack], loc="left", fontsize=11, pad=8)
        ax.set_xlabel("Share of training rows poisoned (%)")
        ax.set_xticks(sorted(part.rate.unique() * 100))
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.06, 1.02),
               fontsize=9, handlelength=2.2)
    fig.suptitle(title, x=0.06, y=1.09, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.subplots_adjust(wspace=0.62)
    fig.savefig(out)
    plt.close(fig)


def make_charts(summary_path: Path, out_dir: Path) -> list[Path]:
    summary = pd.read_csv(summary_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    rf = summary[(summary.model == "random_forest") & (summary.test_set == "heldout")]
    written = []

    path = out_dir / "1_detection_rate.png"
    _two_panel(rf, "recall", "How many attacks does the alarm still catch?",
               "Attacks caught (recall, %)", path, list(DEFENSE_STYLE), ylim=(0, 105))
    written.append(path)

    path = out_dir / "2_false_alarms.png"
    _two_panel(rf, "fpr", "How often does the alarm ring for normal traffic?",
               "False-alarm rate (FPR, %)", path, list(DEFENSE_STYLE))
    written.append(path)

    path = out_dir / "3_poison_found.png"
    poisoned_only = rf[rf.rate > 0]
    _two_panel(poisoned_only, "poison_caught", "How much of the poison does each defence find?",
               "Poisoned rows fixed or removed (%)", path,
               ["knn_relabel", "cv_filter", "outlier_filter"], ylim=(0, 105))
    written.append(path)

    path = out_dir / "4_f1_score.png"
    _two_panel(rf, "f1", "Overall quality (F1 score)", "F1 score (%)", path,
               list(DEFENSE_STYLE), ylim=(0, 105))
    written.append(path)

    # Random Forest vs Logistic Regression under the sneaky attack.
    models = summary[(summary.test_set == "heldout") & (summary.attack == "targeted_flip")]
    if models.model.nunique() > 1:
        path = out_dir / "5_models_compared.png"
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.set_ylim(0, 105)
        for model, dash, suffix in [("random_forest", "-", " (Random Forest)"),
                                    ("logistic_regression", "--", " (Logistic Regression)")]:
            _line_panel(ax, models[models.model == model], "recall", ["none", "knn_relabel"],
                        linestyle=dash, label_suffix=suffix, label_ends=False)
        ax.set_xlabel("Share of training rows poisoned (%)")
        ax.set_ylabel("Attacks caught (recall, %)")
        ax.set_xticks(sorted(models.rate.unique() * 100))
        ax.legend(loc="lower left", fontsize=8.5)
        ax.set_title("Sneaky attack: which detector holds up better?", loc="left",
                     fontsize=12, fontweight="bold", pad=10)
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    # Why KDDTest+ is harder: new attack types the model never saw.
    clean = summary[(summary.model == "random_forest") & (summary.rate == 0)
                    & (summary.defense == "none") & (summary.attack == config.ATTACKS[0])]
    if set(clean.test_set) >= {"heldout", "kddtest"}:
        path = out_dir / "6_heldout_vs_kddtest.png"
        families = ["DoS", "Probe", "R2L", "U2R"]
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        width = 0.38
        for i, (test_set, colour, name) in enumerate([
                ("heldout", "#2a78d6", "Held-out test (same attack types as training)"),
                ("kddtest", "#6250d6", "KDDTest+ (includes brand-new attack types)")]):
            row = clean[clean.test_set == test_set].iloc[0]
            values = [row[f"recall_{f}_mean"] * 100 for f in families]
            positions = [p + (i - 0.5) * (width + 0.03) for p in range(len(families))]
            bars = ax.bar(positions, values, width=width, color=colour, label=name)
            for bar_, value in zip(bars, values):
                ax.annotate(f"{value:.0f}%", (bar_.get_x() + bar_.get_width() / 2, value),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=8.5, color=INK_SOFT)
        ax.set_xticks(range(len(families)), families)
        ax.set_ylim(0, 112)
        ax.set_axisbelow(True)
        ax.set_ylabel("Attacks caught (recall, %)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", fontsize=8.5)
        ax.set_title("Clean Random Forest: caught per attack family", loc="left",
                     fontsize=12, fontweight="bold", pad=10)
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    # Which attack families does the sneaky attacker hide first?
    families = summary[(summary.model == "random_forest") & (summary.test_set == "heldout")
                       & (summary.attack == "targeted_flip") & (summary.defense == "none")].sort_values("rate")
    if not families.empty:
        path = out_dir / "7_families_under_attack.png"
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        ax.set_ylim(0, 105)
        style = [("DoS", "#2a78d6", "o"), ("Probe", "#eb6834", "s"),
                 ("R2L", "#1baf7a", "D"), ("U2R", "#eda100", "^")]
        ends = []
        for family, colour, marker in style:
            y = families[f"recall_{family}_mean"] * 100
            ax.plot(families.rate * 100, y, color=colour, linewidth=2, marker=marker, markersize=6,
                    markeredgecolor="white", markeredgewidth=1.2, label=family)
            ends.append(float(y.iloc[-1]))
        ax.set_xlabel("Share of training rows poisoned (%)")
        ax.set_ylabel("Attacks caught (recall, %)")
        ax.set_xticks(sorted(families.rate.unique() * 100))
        ax.legend(loc="upper right", fontsize=9, ncol=4)
        ax.set_title("Sneaky attack, no defence: caught per attack family", loc="left",
                     fontsize=12, fontweight="bold", pad=10)
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the PoisonGuard charts.")
    parser.add_argument("--quick", action="store_true", help="use results/quick/")
    args = parser.parse_args()
    folder = config.RESULTS_DIR / "quick" if args.quick else config.RESULTS_DIR
    for path in make_charts(folder / "summary.csv", folder / "charts"):
        print(f"  wrote {path.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
