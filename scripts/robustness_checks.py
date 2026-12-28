"""
Two extra checks that answer "would the conclusions change if...?"

  A. ...we trained on the FULL training split (~100,000 rows) instead of 20,000?
  B. ...the "ask the neighbours" defence used different settings
     (k = 5 / 10 / 20 neighbours, 50% / 60% / 80% agreement)?

    python scripts/robustness_checks.py   ->  results/robustness_full_size.csv
                                              results/robustness_knn_settings.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poisonguard import config  # noqa: E402
from poisonguard.attacks import poison  # noqa: E402
from poisonguard.data import download_dataset, load_both, make_splits  # noqa: E402
from poisonguard.defenses import clean, knn_relabel  # noqa: E402
from poisonguard.detector import train_detector  # noqa: E402
from poisonguard.metrics import cleaning_scores, detection_scores  # noqa: E402


def score(X, y, splits, seed):
    model = train_detector("random_forest", X, y, seed)
    return detection_scores(splits.y_heldout, model.predict(splits.X_heldout))


def main() -> None:
    download_dataset()
    train, test = load_both()

    # A. Full-size training data, one seed.
    rows = []
    splits = make_splits(train, test, seed=0, train_size=None)
    print(f"A. full size: {len(splits.y_train):,} training rows", flush=True)
    for rate in [0.0, 0.10, 0.20, 0.30]:
        y_bad, poisoned = poison("targeted_flip", splits.y_train, rate, seed=0)
        for defense in ["none", "knn_relabel", "cv_filter"]:
            started = time.perf_counter()
            cleaned = clean(defense, splits.X_train, y_bad, seed=0)
            s = score(cleaned.X, cleaned.y, splits, seed=0)
            c = cleaning_scores(splits.y_train, y_bad, poisoned, cleaned)
            rows.append({"train_rows": len(splits.y_train), "attack": "targeted_flip", "rate": rate,
                         "defense": defense, "recall": s["recall"], "fpr": s["fpr"],
                         "poison_caught": c["poison_caught"], "seconds": time.perf_counter() - started})
            print(f"   {rate:.0%} {defense:12} recall {s['recall']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "robustness_full_size.csv", index=False)

    # B. kNN settings, three seeds, 20,000 rows.
    rows = []
    print("B. kNN settings", flush=True)
    for seed in [0, 1, 2]:
        splits = make_splits(train, test, seed=seed)
        for attack, rate in [("targeted_flip", 0.10), ("targeted_flip", 0.20), ("random_flip", 0.30)]:
            y_bad, poisoned = poison(attack, splits.y_train, rate, seed=seed)
            for k in [5, 10, 20]:
                for agreement in [0.5, 0.6, 0.8]:
                    cleaned = knn_relabel(splits.X_train, y_bad, k=k, agreement=agreement)
                    s = score(cleaned.X, cleaned.y, splits, seed)
                    c = cleaning_scores(splits.y_train, y_bad, poisoned, cleaned)
                    rows.append({"seed": seed, "attack": attack, "rate": rate, "k": k,
                                 "agreement": agreement, "recall": s["recall"], "fpr": s["fpr"],
                                 "poison_caught": c["poison_caught"], "clean_touched": c["clean_touched"]})
        print(f"   seed {seed} done", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(config.RESULTS_DIR / "robustness_knn_settings.csv", index=False)
    print(frame.groupby(["attack", "rate", "k", "agreement"])[["recall", "fpr", "poison_caught"]]
          .mean().mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
