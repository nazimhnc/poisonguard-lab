"""Tests for the defender (defenses.py)."""

import numpy as np
import pytest

from poisonguard.attacks import random_flip, targeted_flip
from poisonguard.defenses import DEFENSES, clean, cv_filter, knn_relabel, no_defense, outlier_filter
from poisonguard.metrics import cleaning_scores


def test_no_defense_returns_everything_unchanged(blobs):
    X, y = blobs
    result = no_defense(X, y)
    assert result.kept.all() and not result.relabeled.any()
    assert (result.y == y).all() and result.X.shape == X.shape


@pytest.mark.parametrize("attack", [random_flip, targeted_flip])
def test_knn_relabel_finds_most_flipped_labels(blobs, attack):
    X, y = blobs
    y_bad, poisoned = attack(y, rate=0.10, seed=0)
    result = knn_relabel(X, y_bad)
    scores = cleaning_scores(y, y_bad, poisoned, result)
    assert scores["poison_caught"] >= 0.9       # caught at least 90% of the lies
    assert scores["clean_touched"] <= 0.05      # and barely touched honest rows
    assert scores["label_error_after"] < scores["label_error_before"]


@pytest.mark.parametrize("attack", [random_flip, targeted_flip])
def test_cv_filter_removes_most_flipped_labels(blobs, attack):
    X, y = blobs
    y_bad, poisoned = attack(y, rate=0.10, seed=0)
    result = cv_filter(X, y_bad)
    scores = cleaning_scores(y, y_bad, poisoned, result)
    assert scores["poison_caught"] >= 0.8
    assert scores["label_error_after"] < scores["label_error_before"]


def test_outlier_filter_removes_about_the_set_share(blobs):
    X, y = blobs
    result = outlier_filter(X, y, share=0.10)
    for label in (0, 1):
        removed_share = result.removed[y == label].mean()
        assert 0.07 <= removed_share <= 0.13


def test_cv_filter_gives_up_safely_when_one_label_is_gone(blobs):
    X, _ = blobs
    only_normal = np.zeros(len(X), dtype=int)   # an attacker relabelled EVERYTHING as normal
    result = cv_filter(X, only_normal)
    assert result.kept.all()


def test_knn_relabel_handles_tiny_data():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 0])
    result = knn_relabel(X, y, k=10)            # fewer rows than neighbours to ask
    assert (result.y == y).all()


@pytest.mark.parametrize("name", list(DEFENSES))
def test_every_defense_returns_consistent_shapes(blobs, name):
    X, y = blobs
    result = clean(name, X, y)
    assert len(result.X) == len(result.y) == result.kept.sum()
    assert len(result.kept) == len(y)
    assert (result.removed == ~result.kept).all()


def test_unknown_defense_is_rejected(blobs):
    X, y = blobs
    with pytest.raises(ValueError):
        clean("magic", X, y)
