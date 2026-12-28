"""Tests for the scoreboard (metrics.py), checked against numbers worked out by hand."""

import math

import numpy as np

from poisonguard.defenses import CleanResult
from poisonguard.metrics import cleaning_scores, detection_scores, family_recall


def test_detection_scores_match_hand_calculation():
    #            TP TP FN  FP TN TN TN TN
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    s = detection_scores(y_true, y_pred)
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (2, 1, 1, 4)
    assert math.isclose(s["recall"], 2 / 3)
    assert math.isclose(s["precision"], 2 / 3)
    assert math.isclose(s["fpr"], 1 / 5)
    assert math.isclose(s["accuracy"], 6 / 8)
    assert math.isclose(s["f1"], 2 / 3)


def test_detector_that_never_rings_does_not_crash():
    s = detection_scores(np.array([1, 0, 1]), np.array([0, 0, 0]))
    assert s["recall"] == 0 and s["precision"] == 0 and s["f1"] == 0 and s["fpr"] == 0


def test_family_recall():
    predictions = np.array([1, 0, 1, 1, 0])
    families = np.array(["DoS", "DoS", "Probe", "Normal", "Normal"])
    scores = family_recall(predictions, families)
    assert scores["recall_DoS"] == 0.5
    assert scores["recall_Probe"] == 1.0
    assert math.isnan(scores["recall_U2R"])       # no U2R rows -> "not measured", not 0


def test_cleaning_scores():
    y_true = np.array([1, 1, 0, 0])
    y_poisoned = np.array([0, 1, 0, 0])               # row 0 was poisoned
    poisoned = np.array([True, False, False, False])
    # the defence relabelled row 0 back (good) and removed row 3 (an honest row)
    kept = np.array([True, True, True, False])
    relabeled = np.array([True, False, False, False])
    y_after = np.array([1, 1, 0, 0])
    result = CleanResult(X=np.zeros((3, 1)), y=y_after[kept], kept=kept,
                         relabeled=relabeled, removed=~kept, seconds=0.0)
    s = cleaning_scores(y_true, y_poisoned, poisoned, result)
    assert s["poison_caught"] == 1.0
    assert math.isclose(s["clean_touched"], 1 / 3)
    assert s["label_error_before"] == 0.25
    assert s["label_error_after"] == 0.0
