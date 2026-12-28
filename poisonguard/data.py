"""
Step 1 of the project: get the data and get it ready.

In plain words:
  * download the NSL-KDD network-traffic dataset (and check it's the right file),
  * turn every row into numbers a model can read,
  * label every row 0 = normal traffic or 1 = attack,
  * split it into a TRAINING part (which the attacker can poison) and two
    TEST parts (which nobody ever touches, so our scores are honest).
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from poisonguard import config

# The raw files have no header row, so we name the 41 feature columns ourselves
# (names from the original KDD Cup 1999 documentation), then the label, then
# a "difficulty" score that NSL-KDD adds (we drop it: it is not a real feature).
FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
ALL_COLUMNS = FEATURE_COLUMNS + ["label", "difficulty"]

# These three columns are words (like "tcp" or "http"), not numbers.
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]

# Every attack name in NSL-KDD belongs to one of four families.
# We only use this to explain results ("which kind of attack got missed?").
ATTACK_FAMILIES = {
    "DoS": ["apache2", "back", "land", "mailbomb", "neptune", "pod",
            "processtable", "smurf", "teardrop", "udpstorm", "worm"],
    "Probe": ["ipsweep", "mscan", "nmap", "portsweep", "saint", "satan"],
    "R2L": ["ftp_write", "guess_passwd", "httptunnel", "imap", "multihop",
            "named", "phf", "sendmail", "snmpgetattack", "snmpguess", "spy",
            "warezclient", "warezmaster", "xlock", "xsnoop"],
    "U2R": ["buffer_overflow", "loadmodule", "perl", "ps", "rootkit",
            "sqlattack", "xterm"],
}
_FAMILY_OF = {name: fam for fam, names in ATTACK_FAMILIES.items() for name in names}

NORMAL, ATTACK = 0, 1  # the two labels the detector learns


# ---------------------------------------------------------------------------
# Download + check
# ---------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(force: bool = False, data_dir: Path = config.DATA_DIR) -> None:
    """Download KDDTrain+ and KDDTest+ (skips files that are already there and correct)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for part, info in config.DATASET_FILES.items():
        target = data_dir / info["filename"]
        if target.exists() and not force and sha256_of(target) == info["sha256"]:
            print(f"  {info['filename']}: already downloaded and verified")
            continue
        print(f"  {info['filename']}: downloading ...")
        temp = target.with_suffix(".part")
        urllib.request.urlretrieve(info["url"], temp)
        actual = sha256_of(temp)
        if actual != info["sha256"]:
            temp.unlink(missing_ok=True)
            raise RuntimeError(
                f"{info['filename']} does not match the expected fingerprint.\n"
                f"  expected {info['sha256']}\n  got      {actual}\n"
                "The mirror may have changed. Download it from "
                "https://www.unb.ca/cic/datasets/nsl.html and place it in data/raw/."
            )
        temp.rename(target)
        print(f"  {info['filename']}: downloaded and verified")


# ---------------------------------------------------------------------------
# Load + label
# ---------------------------------------------------------------------------
def family_of(label: str) -> str:
    """'normal' -> 'Normal', 'neptune' -> 'DoS', unknown attack -> 'Other'."""
    if label == "normal":
        return "Normal"
    return _FAMILY_OF.get(label, "Other")


def load_nsl_kdd(path: Path) -> pd.DataFrame:
    """Read one NSL-KDD file and add two helper columns:
    is_attack (0/1) and family (Normal / DoS / Probe / R2L / U2R)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run `make data` (or `python -m poisonguard.data`) first."
        )
    frame = pd.read_csv(path, header=None)
    if frame.shape[1] != len(ALL_COLUMNS):
        raise ValueError(
            f"{path.name} has {frame.shape[1]} columns; NSL-KDD files have {len(ALL_COLUMNS)}."
        )
    frame.columns = ALL_COLUMNS
    frame = frame.drop(columns=["difficulty"])
    frame["label"] = frame["label"].astype(str).str.strip().str.rstrip(".")
    frame["is_attack"] = (frame["label"] != "normal").astype(int)
    frame["family"] = frame["label"].map(family_of)
    return frame


# ---------------------------------------------------------------------------
# Turn rows into numbers
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Words -> one-hot columns. Numbers -> log(1+x) then scaled to mean 0, spread 1.

    Why log? Byte counts range from 0 to millions; log squashes that range so one
    huge value doesn't drown out everything else (this matters a lot for the
    'ask the neighbours' defence, which measures distances between rows)."""
    numeric = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    words = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("numbers", numeric, NUMERIC_COLUMNS),
        ("words", words, CATEGORICAL_COLUMNS),
    ])


@dataclass
class Splits:
    """Everything one experiment run needs, already turned into numbers."""
    X_train: np.ndarray        # training rows (the attacker may poison their LABELS)
    y_train: np.ndarray        # clean training labels (0 normal / 1 attack)
    X_heldout: np.ndarray      # clean test rows from the same file (same attack types)
    y_heldout: np.ndarray
    family_heldout: np.ndarray
    X_kddtest: np.ndarray      # clean official test file (includes NEW attack types)
    y_kddtest: np.ndarray
    family_kddtest: np.ndarray
    feature_names: list[str]


def make_splits(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    seed: int,
    train_size: int | None = config.TRAIN_SAMPLE_SIZE,
    heldout_fraction: float = config.HELDOUT_FRACTION,
) -> Splits:
    """Split KDDTrain+ into train / held-out, optionally shrink the training part,
    then fit the number-converter on TRAINING rows only (no peeking at test data)."""
    train_part, heldout_part = train_test_split(
        train_frame,
        test_size=heldout_fraction,
        stratify=train_frame["is_attack"],
        random_state=seed,
    )
    if train_size is not None and train_size < len(train_part):
        train_part, _ = train_test_split(
            train_part,
            train_size=train_size,
            stratify=train_part["is_attack"],
            random_state=seed,
        )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train_part[FEATURE_COLUMNS])
    return Splits(
        X_train=X_train,
        y_train=train_part["is_attack"].to_numpy(),
        X_heldout=preprocessor.transform(heldout_part[FEATURE_COLUMNS]),
        y_heldout=heldout_part["is_attack"].to_numpy(),
        family_heldout=heldout_part["family"].to_numpy(),
        X_kddtest=preprocessor.transform(test_frame[FEATURE_COLUMNS]),
        y_kddtest=test_frame["is_attack"].to_numpy(),
        family_kddtest=test_frame["family"].to_numpy(),
        feature_names=list(preprocessor.get_feature_names_out()),
    )


def load_both(data_dir: Path = config.DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load KDDTrain+ and KDDTest+ as DataFrames."""
    train = load_nsl_kdd(data_dir / config.DATASET_FILES["train"]["filename"])
    test = load_nsl_kdd(data_dir / config.DATASET_FILES["test"]["filename"])
    return train, test


if __name__ == "__main__":
    # `python -m poisonguard.data` downloads the data and prints a short summary.
    print("Getting the NSL-KDD dataset ...")
    download_dataset()
    train, test = load_both()
    for name, frame in [("KDDTrain+", train), ("KDDTest+", test)]:
        counts = frame["family"].value_counts().to_dict()
        print(f"  {name}: {len(frame):,} rows | attacks {frame['is_attack'].mean():.1%} | {counts}")
