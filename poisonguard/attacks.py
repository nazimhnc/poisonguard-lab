"""
Step 2: the ATTACKER (red team).

The attacker cannot touch the model. All they can do is sneak wrong answers
into the training data, like swapping a few answers in a student's answer key.
This is called LABEL FLIPPING (a kind of data poisoning).

  random_flip   - the "messy" attacker: flips labels at random
                  (some normal rows become "attack", some attacks become "normal").
  targeted_flip - the "sneaky" attacker: only relabels ATTACK rows as "normal",
                  so the model learns that attacks are harmless and stays quiet.

`rate` is the attacker's budget: the share of ALL training rows they may change.
Both attacks get the same budget, so they are compared fairly.

Each function returns:
  y_poisoned - the labels after the attack (the original array is not changed)
  poisoned   - True for every row the attacker changed (we use this later to
               check how many poisoned rows each defence managed to catch)
"""

from __future__ import annotations

import numpy as np

from poisonguard.data import ATTACK, NORMAL


def _check(y: np.ndarray, rate: float) -> np.ndarray:
    y = np.asarray(y)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be between 0 and 1, got {rate}")
    if not np.isin(y, [NORMAL, ATTACK]).all():
        raise ValueError("labels must be 0 (normal) or 1 (attack)")
    return y


def random_flip(y: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Pick `rate` of all rows at random and swap their label (0 <-> 1)."""
    y = _check(y, rate)
    rng = np.random.default_rng(seed)
    budget = int(round(rate * len(y)))
    chosen = rng.choice(len(y), size=budget, replace=False)

    y_poisoned = y.copy()
    y_poisoned[chosen] = 1 - y_poisoned[chosen]
    poisoned = np.zeros(len(y), dtype=bool)
    poisoned[chosen] = True
    return y_poisoned, poisoned


def targeted_flip(y: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Pick attack rows at random and relabel them as normal.

    The budget is `rate` x (all rows). If the budget is bigger than the number
    of attack rows, every attack row is flipped (the attacker can't do more)."""
    y = _check(y, rate)
    rng = np.random.default_rng(seed)
    attack_rows = np.flatnonzero(y == ATTACK)
    budget = min(int(round(rate * len(y))), len(attack_rows))
    chosen = rng.choice(attack_rows, size=budget, replace=False)

    y_poisoned = y.copy()
    y_poisoned[chosen] = NORMAL
    poisoned = np.zeros(len(y), dtype=bool)
    poisoned[chosen] = True
    return y_poisoned, poisoned


ATTACKS = {
    "random_flip": random_flip,
    "targeted_flip": targeted_flip,
}

# Short, human names used in charts, the demo and the report.
ATTACK_NAMES = {
    "random_flip": "Random flip (messy attacker)",
    "targeted_flip": "Targeted flip (sneaky attacker)",
}


def poison(name: str, y: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Run an attack by name, e.g. poison("targeted_flip", y, 0.2, seed=0)."""
    if name not in ATTACKS:
        raise ValueError(f"unknown attack '{name}'. Choose from {sorted(ATTACKS)}")
    return ATTACKS[name](y, rate, seed)
