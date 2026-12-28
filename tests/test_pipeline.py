"""End-to-end test: poison -> clean -> train -> score, on synthetic data."""

import numpy as np

from poisonguard.data import Splits
from poisonguard.detector import train_detector
from poisonguard.experiment import run_one, summarise

import pandas as pd


def _splits_from_blobs(blobs) -> Splits:
    X, y = blobs
    families = np.where(y == 1, "DoS", "Normal")
    return Splits(
        X_train=X[:400], y_train=y[:400],
        X_heldout=X[400:], y_heldout=y[400:], family_heldout=families[400:],
        X_kddtest=X[400:], y_kddtest=y[400:], family_kddtest=families[400:],
        feature_names=[f"f{i}" for i in range(X.shape[1])],
    )


def test_clean_detector_meets_the_baseline_target(blobs):
    rows = run_one(_splits_from_blobs(blobs), "random_flip", 0.0, "none", ["random_forest"], seed=0)
    heldout = next(r for r in rows if r["test_set"] == "heldout")
    assert heldout["precision"] >= 0.8 and heldout["recall"] >= 0.8   # baseline target


def _heldout(rows):
    return next(r for r in rows if r["test_set"] == "heldout")


def test_sneaky_poisoning_hurts(blobs):
    splits = _splits_from_blobs(blobs)
    clean = _heldout(run_one(splits, "targeted_flip", 0.0, "none", ["random_forest"], seed=0))
    poisoned = _heldout(run_one(splits, "targeted_flip", 0.4, "none", ["random_forest"], seed=0))
    assert poisoned["recall"] < clean["recall"] - 0.2


def test_defence_helps_when_poison_is_a_minority_of_the_class(blobs):
    splits = _splits_from_blobs(blobs)
    # 15% of all rows = about 30% of the attack rows: the honest attacks still outnumber the lies
    none = _heldout(run_one(splits, "targeted_flip", 0.15, "none", ["random_forest"], seed=0))
    knn = _heldout(run_one(splits, "targeted_flip", 0.15, "knn_relabel", ["random_forest"], seed=0))
    assert knn["label_error_after"] < none["label_error_after"] / 2
    assert knn["recall"] >= none["recall"]


def test_known_limit_neighbours_cannot_fix_a_class_that_is_mostly_poisoned(blobs):
    # 40% of all rows = about 80% of the attack rows. Now most "neighbours" of an
    # attack carry the lie, so asking them makes things worse. This is a real
    # limit of the method, written down as a test so it is never forgotten.
    splits = _splits_from_blobs(blobs)
    knn = _heldout(run_one(splits, "targeted_flip", 0.4, "knn_relabel", ["random_forest"], seed=0))
    assert knn["label_error_after"] >= knn["label_error_before"]


def test_run_one_produces_every_column(blobs):
    rows = run_one(_splits_from_blobs(blobs), "random_flip", 0.1, "cv_filter",
                   ["random_forest", "logistic_regression"], seed=0)
    assert len(rows) == 4                                   # 2 models x 2 test sets
    for key in ["recall", "precision", "fpr", "poison_caught", "defense_seconds", "ms_per_1000_rows"]:
        assert key in rows[0]


def test_summary_averages_over_seeds(blobs):
    splits = _splits_from_blobs(blobs)
    rows = []
    for seed in (0, 1):
        rows += run_one(splits, "random_flip", 0.1, "none", ["random_forest"], seed=seed)
    summary = summarise(pd.DataFrame(rows))
    assert (summary["runs"] == 2).all()
    assert "recall_mean" in summary and "recall_std" in summary


def test_one_class_training_data_does_not_crash():
    X = np.random.default_rng(0).normal(size=(50, 3))
    detector = train_detector("logistic_regression", X, np.zeros(50, dtype=int))
    assert (detector.predict(X) == 0).all()
