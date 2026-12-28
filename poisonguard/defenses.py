"""
Step 3: the DEFENDER (blue team).

Before we train the alarm, we run the training data through a "cleaner"
that tries to spot the rows with wrong labels. Each cleaner either FIXES a
label (puts it back) or REMOVES the row.

  none           - no cleaning (the baseline we compare against).
  knn_relabel    - "Ask the neighbours." Look at the 10 most similar rows.
                   If most of them have the other label, this label is
                   probably a lie, so flip it back.
                   (Label sanitisation, Paudice et al., 2018.)
  cv_filter      - "Get a second opinion." Cut the data into 5 parts, train a
                   model on 4 parts and let it judge the 5th, then rotate.
                   If the judge disagrees with a row's label, remove the row.
                   (Classification filter, Brodley & Friedl, 1999; the same
                   out-of-sample idea as Confident Learning, Northcutt et al., 2021.)
  outlier_filter - "Remove the weird ones." For each label, remove the 10% of
                   rows that look least like the rest (Isolation Forest).
                   A common, simple idea - we test whether it is good enough.

Every defence only sees the (possibly poisoned) labels. It never sees which
rows were actually poisoned. That information is used only for scoring.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

from poisonguard import config


@dataclass
class CleanResult:
    """What a defence hands back."""
    X: np.ndarray            # the training rows that were kept
    y: np.ndarray            # their labels after cleaning
    kept: np.ndarray         # True for rows that were kept (same length as the input)
    relabeled: np.ndarray    # True for rows whose label the defence changed
    removed: np.ndarray      # True for rows the defence threw away
    seconds: float           # how long the cleaning took


def _result(X, y_new, kept, relabeled, started) -> CleanResult:
    return CleanResult(
        X=X[kept],
        y=y_new[kept],
        kept=kept,
        relabeled=relabeled,
        removed=~kept,
        seconds=time.perf_counter() - started,
    )


def no_defense(X: np.ndarray, y: np.ndarray, seed: int = 0) -> CleanResult:
    """Do nothing. Used as the baseline."""
    started = time.perf_counter()
    everything = np.ones(len(y), dtype=bool)
    return _result(X, y.copy(), everything, np.zeros(len(y), dtype=bool), started)


def knn_relabel(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    k: int = config.KNN_NEIGHBOURS,
    agreement: float = config.KNN_AGREEMENT,
) -> CleanResult:
    """Ask each row's k nearest neighbours. If at least `agreement` of them
    carry the other label, flip this row's label to match them."""
    started = time.perf_counter()
    if len(y) <= k:
        return no_defense(X, y)  # too few rows to ask k neighbours

    # kneighbors() with no X returns each row's neighbours EXCLUDING the row itself.
    finder = NearestNeighbors(n_neighbors=k).fit(X)
    _, neighbour_ids = finder.kneighbors()
    disagree_share = (y[neighbour_ids] != y[:, None]).mean(axis=1)

    relabeled = disagree_share >= agreement
    y_new = y.copy()
    y_new[relabeled] = 1 - y_new[relabeled]
    return _result(X, y_new, np.ones(len(y), dtype=bool), relabeled, started)


def cv_filter(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    folds: int = config.CV_FOLDS,
) -> CleanResult:
    """Let a model that has NEVER SEEN a row judge that row's label.

    The data is cut into `folds` parts. A 'judge' model is trained on all parts
    but one and predicts the left-out part; this repeats until every row has been
    judged once. Rows where the judge disagrees with the label are removed.
    This is the classic 'classification filter' (Brodley & Friedl, 1999).
    The judge uses leaves of at least 5 rows, so it cannot simply memorise a
    single lying row."""
    started = time.perf_counter()
    class_counts = np.bincount(y, minlength=2)
    if class_counts.min() < folds:
        # One label (almost) disappeared - e.g. every attack was relabelled normal.
        # There is nothing to compare against, so this defence cannot judge.
        return no_defense(X, y)

    judge = RandomForestClassifier(n_estimators=50, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    second_opinion = cross_val_predict(judge, X, y, cv=splitter)

    kept = second_opinion == y
    return _result(X, y.copy(), kept, np.zeros(len(y), dtype=bool), started)


def outlier_filter(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    share: float = config.OUTLIER_SHARE,
) -> CleanResult:
    """For each label separately, remove the `share` of rows that look most unusual."""
    started = time.perf_counter()
    kept = np.ones(len(y), dtype=bool)
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        if len(rows) < 10:
            continue  # too few rows to learn what "usual" looks like
        forest = IsolationForest(contamination=share, random_state=seed, n_jobs=-1)
        is_outlier = forest.fit_predict(X[rows]) == -1
        kept[rows[is_outlier]] = False
    return _result(X, y.copy(), kept, np.zeros(len(y), dtype=bool), started)


DEFENSES = {
    "none": no_defense,
    "knn_relabel": knn_relabel,
    "cv_filter": cv_filter,
    "outlier_filter": outlier_filter,
}

DEFENSE_NAMES = {
    "none": "No defence",
    "knn_relabel": "Ask the neighbours (kNN relabel)",
    "cv_filter": "Second opinion (cross-val filter)",
    "outlier_filter": "Remove the weird ones (outlier filter)",
}


def clean(name: str, X: np.ndarray, y: np.ndarray, seed: int = 0) -> CleanResult:
    """Run a defence by name, e.g. clean("knn_relabel", X, y)."""
    if name not in DEFENSES:
        raise ValueError(f"unknown defence '{name}'. Choose from {sorted(DEFENSES)}")
    return DEFENSES[name](X, np.asarray(y), seed=seed)
