"""Tests for the attacker (attacks.py)."""

import numpy as np
import pytest

from poisonguard.attacks import poison, random_flip, targeted_flip

Y = np.array([0, 1] * 50)  # 100 labels: 50 normal, 50 attack


def test_random_flip_changes_exactly_the_budget():
    y_new, poisoned = random_flip(Y, rate=0.2, seed=0)
    assert poisoned.sum() == 20
    assert ((y_new != Y) == poisoned).all()      # the mask marks exactly the changed rows


def test_targeted_flip_only_turns_attacks_into_normal():
    y_new, poisoned = targeted_flip(Y, rate=0.2, seed=0)
    assert poisoned.sum() == 20
    assert (Y[poisoned] == 1).all()              # only attack rows were chosen
    assert (y_new[poisoned] == 0).all()          # ...and they are now labelled normal
    assert (y_new[~poisoned] == Y[~poisoned]).all()


def test_targeted_flip_cannot_flip_more_attacks_than_exist():
    y_new, poisoned = targeted_flip(Y, rate=0.9, seed=0)
    assert poisoned.sum() == 50                  # only 50 attacks exist
    assert (y_new == 0).all()


@pytest.mark.parametrize("attack", ["random_flip", "targeted_flip"])
def test_zero_rate_changes_nothing(attack):
    y_new, poisoned = poison(attack, Y, 0.0, seed=0)
    assert (y_new == Y).all() and not poisoned.any()


@pytest.mark.parametrize("attack", ["random_flip", "targeted_flip"])
def test_input_is_not_modified(attack):
    original = Y.copy()
    poison(attack, Y, 0.3, seed=0)
    assert (Y == original).all()


@pytest.mark.parametrize("attack", ["random_flip", "targeted_flip"])
def test_same_seed_same_result_different_seed_different_result(attack):
    a, _ = poison(attack, Y, 0.3, seed=7)
    b, _ = poison(attack, Y, 0.3, seed=7)
    c, _ = poison(attack, Y, 0.3, seed=8)
    assert (a == b).all()
    assert not (a == c).all()


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        random_flip(Y, rate=1.5, seed=0)
    with pytest.raises(ValueError):
        random_flip(np.array([0, 2, 1]), rate=0.1, seed=0)
    with pytest.raises(ValueError):
        poison("delete_everything", Y, 0.1, seed=0)
