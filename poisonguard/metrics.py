"""
Step 5: the SCOREBOARD.

Detection scores (how good is the alarm?):
  recall     - "Of all real attacks, how many did we catch?"  (also called detection rate)
  precision  - "When the alarm rang, how often was it a real attack?"
  f1         - one number that balances recall and precision
  fpr        - false-positive rate: "Of all normal traffic, how much did we wrongly flag?"
  accuracy   - share of all rows we got right

Cleaning scores (how good is the defence?):
  poison_caught      - share of poisoned rows the defence fixed or removed
  clean_touched      - share of honest rows the defence wrongly fixed or removed
  label_error_before - share of training labels that are wrong before cleaning
  label_error_after  - share of training labels that are still wrong after cleaning
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix

from poisonguard.defenses import CleanResult

FAMILIES = ["DoS", "Probe", "R2L", "U2R"]


def _share(part: float, whole: float) -> float:
    return float(part / whole) if whole else float("nan")


def detection_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """All detection scores for one set of predictions (1 = attack is 'positive')."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = _share(tp, tp + fp) if (tp + fp) else 0.0
    recall = _share(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "accuracy": _share(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": _share(fp, fp + tn),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def family_recall(y_pred: np.ndarray, families: np.ndarray) -> dict:
    """Detection rate for each attack family, e.g. {'recall_DoS': 0.99, ...}."""
    scores = {}
    for family in FAMILIES:
        rows = families == family
        scores[f"recall_{family}"] = float(y_pred[rows].mean()) if rows.any() else float("nan")
    return scores


def cleaning_scores(y_true: np.ndarray, y_poisoned: np.ndarray,
                    poisoned: np.ndarray, result: CleanResult) -> dict:
    """How well did a defence find the poisoned rows without hurting honest rows?"""
    touched = result.relabeled | result.removed
    honest = ~poisoned
    still_wrong = result.y != y_true[result.kept]
    return {
        "rows_poisoned": int(poisoned.sum()),
        "rows_removed": int(result.removed.sum()),
        "rows_relabeled": int(result.relabeled.sum()),
        "poison_caught": _share((touched & poisoned).sum(), poisoned.sum()),
        "clean_touched": _share((touched & honest).sum(), honest.sum()),
        "label_error_before": float((y_poisoned != y_true).mean()),
        "label_error_after": float(still_wrong.mean()) if len(still_wrong) else float("nan"),
    }
