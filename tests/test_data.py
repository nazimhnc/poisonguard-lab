"""Tests for loading and preparing data (data.py), using fake files in the NSL-KDD format."""

import hashlib

import numpy as np
import pytest

from poisonguard.data import family_of, load_nsl_kdd, make_splits, sha256_of


def test_load_adds_labels_and_families(fake_files):
    train_path, _ = fake_files
    frame = load_nsl_kdd(train_path)
    assert "difficulty" not in frame.columns
    assert set(frame["is_attack"].unique()) == {0, 1}
    assert (frame.loc[frame.label == "normal", "is_attack"] == 0).all()
    assert not frame["label"].str.endswith(".").any()      # "neptune." became "neptune"
    assert set(frame["family"]) <= {"Normal", "DoS", "Probe", "R2L", "U2R", "Other"}


def test_family_mapping():
    assert family_of("normal") == "Normal"
    assert family_of("neptune") == "DoS"
    assert family_of("portsweep") == "Probe"
    assert family_of("guess_passwd") == "R2L"
    assert family_of("rootkit") == "U2R"
    assert family_of("brandnewattack") == "Other"


def test_missing_file_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make data"):
        load_nsl_kdd(tmp_path / "nope.txt")


def test_wrong_column_count_is_rejected(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("1,2,3\n4,5,6\n")
    with pytest.raises(ValueError, match="columns"):
        load_nsl_kdd(bad)


def test_splits_have_the_right_sizes_and_handle_new_categories(fake_files):
    train_path, test_path = fake_files
    train, test = load_nsl_kdd(train_path), load_nsl_kdd(test_path)
    splits = make_splits(train, test, seed=0, train_size=200, heldout_fraction=0.2)

    assert len(splits.y_train) == 200
    assert len(splits.y_heldout) == 80                       # 20% of 400
    assert len(splits.y_kddtest) == 120
    width = splits.X_train.shape[1]
    assert splits.X_heldout.shape[1] == width == splits.X_kddtest.shape[1]
    assert np.isfinite(splits.X_kddtest).all()               # the unseen service "gopher" didn't break anything


def test_sha256(tmp_path):
    file = tmp_path / "x.txt"
    file.write_bytes(b"poison")
    assert sha256_of(file) == hashlib.sha256(b"poison").hexdigest()
