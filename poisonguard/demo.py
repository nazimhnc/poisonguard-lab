"""
The LIVE DEMO. It tells the whole project as a 3-step story in about 10 seconds.

  STEP 1  train the alarm on clean data          -> it catches almost every attack
  STEP 2  the attacker poisons the training data -> the alarm goes quiet
  STEP 3  clean the data first, then train       -> the alarm works again

Examples:
  python -m poisonguard.demo
  python -m poisonguard.demo --attack random_flip --rate 0.4 --defense cv_filter
  python -m poisonguard.demo --compare            (every defence side by side)
"""

from __future__ import annotations

import argparse
import time

from poisonguard import config
from poisonguard.attacks import ATTACK_NAMES, poison
from poisonguard.data import download_dataset, load_both, make_splits
from poisonguard.defenses import DEFENSE_NAMES, clean
from poisonguard.detector import MODEL_NAMES, train_detector
from poisonguard.metrics import cleaning_scores, detection_scores

BAR_WIDTH = 30


def bar(share: float) -> str:
    """0.75 -> '██████████████████████░░░░░░░░'"""
    filled = int(round(share * BAR_WIDTH))
    return "█" * filled + "░" * (BAR_WIDTH - filled)


def score(model: str, X, y, splits, seed: int) -> dict:
    detector = train_detector(model, X, y, seed)
    return detection_scores(splits.y_heldout, detector.predict(splits.X_heldout))


def show(scores: dict, note: str = "") -> None:
    print(f"        catches attacks  {bar(scores['recall'])} {scores['recall']:6.1%}")
    print(f"        false alarms     {bar(scores['fpr'])} {scores['fpr']:6.1%}   {note}")


def story(attack: str, rate: float, defense: str, model: str, seed: int, rows: int) -> None:
    started = time.perf_counter()
    download_dataset()
    train, test = load_both()
    splits = make_splits(train, test, seed, rows)
    print()
    print("PoisonGuard - can poisoned training data switch off an intrusion alarm?")
    print("=" * 72)
    print(f"Detector: {MODEL_NAMES[model]} | training rows: {len(splits.y_train):,} | "
          f"test rows (never poisoned): {len(splits.y_heldout):,}")

    print("\nSTEP 1  Train the alarm on CLEAN data")
    clean_scores = score(model, splits.X_train, splits.y_train, splits, seed)
    show(clean_scores)

    y_bad, poisoned = poison(attack, splits.y_train, rate, seed)
    print(f"\nSTEP 2  The attacker poisons {rate:.0%} of the training rows")
    what = ('attack rows relabelled "normal"' if attack == "targeted_flip"
            else "labels swapped at random")
    print(f"        {ATTACK_NAMES[attack]}: {poisoned.sum():,} {what}")
    bad_scores = score(model, splits.X_train, y_bad, splits, seed)
    drop = clean_scores["recall"] - bad_scores["recall"]
    show(bad_scores, "<- the alarm went quiet" if drop > 0.05 else "<- barely hurt")

    print(f"\nSTEP 3  Clean the data first with: {DEFENSE_NAMES[defense]}")
    cleaned = clean(defense, splits.X_train, y_bad, seed)
    c = cleaning_scores(splits.y_train, y_bad, poisoned, cleaned)
    caught = c["poison_caught"]
    print(f"        found {caught:.0%} of the poisoned rows | "
          f"wrongly touched {c['clean_touched']:.1%} of honest rows | took {cleaned.seconds:.1f}s")
    fixed_scores = score(model, cleaned.X, cleaned.y, splits, seed)
    regained = fixed_scores["recall"] - bad_scores["recall"]
    show(fixed_scores, "<- protection restored" if regained > 0.05 else "<- did not help much")

    print("\nIn one sentence:")
    print(f"  Poisoning {rate:.0%} of the labels moved attack detection from "
          f"{clean_scores['recall']:.1%} to {bad_scores['recall']:.1%}; "
          f"with '{DEFENSE_NAMES[defense]}' it was {fixed_scores['recall']:.1%}.")
    print(f"\n(finished in {time.perf_counter() - started:.0f}s)")


def compare(attack: str, rate: float, model: str, seed: int, rows: int) -> None:
    """Every defence side by side for one attack."""
    download_dataset()
    train, test = load_both()
    splits = make_splits(train, test, seed, rows)
    y_bad, poisoned = poison(attack, splits.y_train, rate, seed)
    print(f"\n{ATTACK_NAMES[attack]}, {rate:.0%} poisoned, {MODEL_NAMES[model]}\n")
    print(f"{'Defence':42} {'catches':>8} {'false alarms':>13} {'poison found':>13}")
    print("-" * 79)
    for defense in config.DEFENSES:
        cleaned = clean(defense, splits.X_train, y_bad, seed)
        c = cleaning_scores(splits.y_train, y_bad, poisoned, cleaned)
        s = score(model, cleaned.X, cleaned.y, splits, seed)
        found = "-" if defense == "none" else f"{c['poison_caught']:.0%}"
        print(f"{DEFENSE_NAMES[defense]:42} {s['recall']:8.1%} {s['fpr']:13.1%} {found:>13}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PoisonGuard live demo")
    parser.add_argument("--attack", default="targeted_flip", choices=list(ATTACK_NAMES))
    parser.add_argument("--rate", type=float, default=0.15, help="share of training rows poisoned (0-1)")
    parser.add_argument("--defense", default="cv_filter", choices=[d for d in DEFENSE_NAMES if d != "none"])
    parser.add_argument("--model", default="random_forest", choices=list(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", type=int, default=config.TRAIN_SAMPLE_SIZE, help="training rows to use")
    parser.add_argument("--compare", action="store_true", help="show every defence side by side")
    args = parser.parse_args()
    if not 0 <= args.rate <= 1:
        parser.error("--rate must be between 0 and 1 (for example 0.3 means 30%)")
    if args.compare:
        compare(args.attack, args.rate, args.model, args.seed, args.rows)
    else:
        story(args.attack, args.rate, args.defense, args.model, args.seed, args.rows)


if __name__ == "__main__":
    main()
