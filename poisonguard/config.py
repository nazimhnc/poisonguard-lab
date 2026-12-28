"""
All the settings for the project live in this one file.

If you want to change how big the experiment is, how many times it repeats,
or which poison levels we test, change it HERE and nowhere else.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

# ---------------------------------------------------------------------------
# The dataset: NSL-KDD (a public, cleaned-up version of KDD Cup 1999).
# Official home: https://www.unb.ca/cic/datasets/nsl.html
# We download from a public GitHub mirror and check the SHA-256 fingerprint,
# so we know we got exactly the same file every time.
# ---------------------------------------------------------------------------
DATASET_FILES = {
    "train": {
        "filename": "KDDTrain+.txt",
        "url": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
        "sha256": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
        "rows": 125_973,
    },
    "test": {
        "filename": "KDDTest+.txt",
        "url": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
        "sha256": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
        "rows": 22_544,
    },
}

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------
# What share of the TRAINING rows the attacker is allowed to poison.
# 0.0 = no attack, 0.40 = the attacker controls 40% of the training labels.
POISON_RATES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]

# The two attacks (see attacks.py) and four defences (see defenses.py).
ATTACKS = ["random_flip", "targeted_flip"]
DEFENSES = ["none", "knn_relabel", "cv_filter", "outlier_filter"]

# The two detectors (see detector.py).
MODELS = ["random_forest", "logistic_regression"]

# Every experiment is repeated with these random seeds, and we report the
# average and the spread. Same seeds = same numbers every time you run it.
SEEDS = [0, 1, 2, 3, 4]

# How many training rows each run uses. The full training split has ~100k rows;
# 20k keeps one full experiment under ~15 minutes on a laptop while still
# being large. Set to None to use everything (slower).
TRAIN_SAMPLE_SIZE = 20_000

# Share of KDDTrain+ that we lock away as a clean "held-out" test set.
HELDOUT_FRACTION = 0.20

# Quick mode (used by `make quick` and the tests): smaller and faster.
QUICK = {
    "POISON_RATES": [0.0, 0.10, 0.30],
    "SEEDS": [0],
    "TRAIN_SAMPLE_SIZE": 5_000,
    "MODELS": ["random_forest"],
}

# ---------------------------------------------------------------------------
# Defence settings (explained in defenses.py)
# ---------------------------------------------------------------------------
KNN_NEIGHBOURS = 10          # how many neighbours we "ask"
KNN_AGREEMENT = 0.6          # relabel if at least 60% of neighbours disagree
CV_FOLDS = 5                 # how many pieces we cut the data into (thresholds are learned, see defenses.py)
OUTLIER_SHARE = 0.10         # the outlier filter removes the weirdest 10% of each class
