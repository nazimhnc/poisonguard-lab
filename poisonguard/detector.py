"""
Step 4: the ALARM (the intrusion detector).

An intrusion detection system (IDS) looks at network connections and says
"normal" or "attack". Ours is a machine-learning model that learns from
labelled examples, so if the labels are poisoned, it learns the wrong lesson.

We test two common detectors:
  random_forest        - many small decision trees that vote (strong, popular for IDS).
  logistic_regression  - one weighted sum of the features (simple, fast baseline).
"""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
}


def build_detector(name: str, seed: int = 0):
    """Return a fresh, untrained detector."""
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000)
    raise ValueError(f"unknown model '{name}'. Choose from {sorted(MODEL_NAMES)}")


def train_detector(name: str, X: np.ndarray, y: np.ndarray, seed: int = 0):
    """Train a detector. If the training labels contain only ONE class (an attacker
    with a huge budget can relabel every attack as normal), no real model can be
    trained, so we fall back to a model that always answers that one class -
    which is exactly what a real system would end up doing."""
    if len(np.unique(y)) < 2:
        return DummyClassifier(strategy="most_frequent").fit(X, y)
    return build_detector(name, seed).fit(X, y)
