"""
Step 6: the EXPERIMENT. Runs every combination and writes the results.

For every seed (repeat), poison level, attack and defence:
  1. poison the training labels            (attacks.py)
  2. clean them with the defence           (defenses.py)
  3. train each detector                   (detector.py)
  4. score it on two CLEAN test sets       (metrics.py)
       heldout - 20% of KDDTrain+ we locked away (same kinds of attacks)
       kddtest - the official KDDTest+ file (includes attack types never seen in training)

Output:
  results/results.csv   - one line per run (every number we measured)
  results/summary.csv   - average and spread over the 5 seeds
  results/summary.md    - the headline tables, ready to paste into the report
  results/run_info.json - settings, library versions and run time (for reproducibility)

Run it:   python -m poisonguard.experiment          (full, ~10-15 min)
          python -m poisonguard.experiment --quick  (small, ~1 min)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from poisonguard import config
from poisonguard.attacks import poison
from poisonguard.data import download_dataset, load_both, make_splits
from poisonguard.defenses import clean
from poisonguard.detector import train_detector
from poisonguard.metrics import cleaning_scores, detection_scores, family_recall

GROUP_COLUMNS = ["model", "test_set", "attack", "rate", "defense"]
SUMMARY_METRICS = [
    "recall", "precision", "f1", "fpr", "accuracy",
    "recall_DoS", "recall_Probe", "recall_R2L", "recall_U2R",
    "poison_caught", "clean_touched", "label_error_before", "label_error_after",
    "defense_seconds", "train_seconds", "ms_per_1000_rows",
]


def run_one(splits, attack: str, rate: float, defense: str, models: list[str], seed: int) -> list[dict]:
    """Poison -> clean -> train -> test, for one combination. Returns result rows."""
    y_poisoned, poisoned = poison(attack, splits.y_train, rate, seed)
    cleaned = clean(defense, splits.X_train, y_poisoned, seed)
    cleaning = cleaning_scores(splits.y_train, y_poisoned, poisoned, cleaned)

    rows = []
    for model_name in models:
        started = time.perf_counter()
        detector = train_detector(model_name, cleaned.X, cleaned.y, seed)
        train_seconds = time.perf_counter() - started

        test_sets = {
            "heldout": (splits.X_heldout, splits.y_heldout, splits.family_heldout),
            "kddtest": (splits.X_kddtest, splits.y_kddtest, splits.family_kddtest),
        }
        for test_name, (X_test, y_test, families) in test_sets.items():
            started = time.perf_counter()
            predictions = detector.predict(X_test)
            ms_per_1000 = (time.perf_counter() - started) * 1000 / len(X_test) * 1000
            rows.append({
                "seed": seed, "model": model_name, "test_set": test_name,
                "attack": attack, "rate": rate, "defense": defense,
                **detection_scores(y_test, predictions),
                **family_recall(predictions, families),
                **cleaning,
                "defense_seconds": cleaned.seconds,
                "train_seconds": train_seconds,
                "ms_per_1000_rows": ms_per_1000,
                "train_rows_used": len(cleaned.y),
            })
    return rows


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Average and standard deviation over seeds for every combination."""
    grouped = results.groupby(GROUP_COLUMNS)[SUMMARY_METRICS]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
    summary["runs"] = results.groupby(GROUP_COLUMNS).size()
    return summary.reset_index()


def _pct(value: float) -> str:
    return "-" if pd.isna(value) else f"{value * 100:.1f}"


def headline_tables(summary: pd.DataFrame) -> str:
    """Markdown tables for the report (Random Forest, held-out test set)."""
    from poisonguard.attacks import ATTACK_NAMES
    from poisonguard.defenses import DEFENSE_NAMES

    lines = ["# Headline results", "",
             "Random Forest, held-out test set, mean over seeds. All numbers are percentages.", ""]
    focus = summary[(summary.model == "random_forest") & (summary.test_set == "heldout")]
    rates = sorted(focus.rate.unique())

    for metric, title in [("recall", "Detection rate (recall): share of attacks caught"),
                          ("fpr", "False-alarm rate (FPR): share of normal traffic wrongly flagged"),
                          ("f1", "F1 score"),
                          ("poison_caught", "Share of poisoned rows the defence fixed or removed")]:
        for attack in config.ATTACKS:
            part = focus[focus.attack == attack]
            if part.empty:
                continue
            lines += [f"## {title} - {ATTACK_NAMES[attack]}", "",
                      "| Defence | " + " | ".join(f"{int(r * 100)}% poisoned" for r in rates) + " |",
                      "|---|" + "---|" * len(rates)]
            for defense in config.DEFENSES:
                if metric == "poison_caught" and defense == "none":
                    continue
                cells = []
                for rate in rates:
                    match = part[(part.defense == defense) & (part.rate == rate)]
                    mean = match[f"{metric}_mean"].iloc[0] if len(match) else float("nan")
                    std = match[f"{metric}_std"].iloc[0] if len(match) else float("nan")
                    cell = _pct(mean)
                    if not pd.isna(std) and cell != "-":
                        cell += f" ± {std * 100:.1f}"
                    cells.append(cell)
                lines.append(f"| {DEFENSE_NAMES.get(defense, defense)} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def run_grid(quick: bool = False, out_dir: Path | None = None) -> pd.DataFrame:
    """Run the whole experiment and save everything to `out_dir`."""
    settings = {
        "POISON_RATES": config.POISON_RATES, "SEEDS": config.SEEDS,
        "TRAIN_SAMPLE_SIZE": config.TRAIN_SAMPLE_SIZE, "MODELS": config.MODELS,
        "ATTACKS": config.ATTACKS, "DEFENSES": config.DEFENSES,
    }
    if quick:
        settings.update(config.QUICK)
    out_dir = out_dir or (config.RESULTS_DIR / "quick" if quick else config.RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    download_dataset()
    train_frame, test_frame = load_both()

    combos = [(a, r, d) for r in settings["POISON_RATES"]
              for a in settings["ATTACKS"] for d in settings["DEFENSES"]]
    total = len(combos) * len(settings["SEEDS"])
    print(f"Running {total} combinations "
          f"({len(settings['SEEDS'])} seeds x {len(combos)} attack/level/defence) ...")

    all_rows, done, started = [], 0, time.perf_counter()
    for seed in settings["SEEDS"]:
        splits = make_splits(train_frame, test_frame, seed, settings["TRAIN_SAMPLE_SIZE"])
        for attack, rate, defense in combos:
            all_rows += run_one(splits, attack, rate, defense, settings["MODELS"], seed)
            done += 1
            if done % 8 == 0 or done == total:
                elapsed = time.perf_counter() - started
                print(f"  [{done:>3}/{total}] {elapsed:6.0f}s elapsed", flush=True)

    results = pd.DataFrame(all_rows)
    summary = summarise(results)
    results.to_csv(out_dir / "results.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(headline_tables(summary))
    (out_dir / "run_info.json").write_text(json.dumps({
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "quick": quick,
        "settings": settings,
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "machine": f"{platform.system()} {platform.machine()}",
    }, indent=2))
    print(f"Saved results to {out_dir}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PoisonGuard experiment.")
    parser.add_argument("--quick", action="store_true", help="small, fast version (~1 minute)")
    args = parser.parse_args()
    run_grid(quick=args.quick)


if __name__ == "__main__":
    main()
