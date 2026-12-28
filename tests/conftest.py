"""
Shared test data. Everything here is SYNTHETIC (made up by the code),
so the tests never need the real dataset and run in a few seconds.
"""

import numpy as np
import pytest

from poisonguard.data import ALL_COLUMNS, CATEGORICAL_COLUMNS


@pytest.fixture
def blobs():
    """Two clearly separate clouds of points: label 0 around -2, label 1 around +2."""
    rng = np.random.default_rng(42)
    n = 300
    X = np.vstack([rng.normal(-2.0, 1.0, size=(n, 5)), rng.normal(2.0, 1.0, size=(n, 5))])
    y = np.array([0] * n + [1] * n)
    order = rng.permutation(len(y))
    return X[order], y[order]


def write_fake_nsl_kdd(path, rows: int = 200, seed: int = 0, extra_service: str | None = None):
    """Write a file in the exact NSL-KDD format (43 columns, no header), filled with fake values."""
    rng = np.random.default_rng(seed)
    labels = ["normal", "neptune", "smurf", "portsweep", "guess_passwd", "rootkit", "brandnewattack"]
    services = ["http", "ftp", "smtp", "private"] + ([extra_service] if extra_service else [])
    lines = []
    for i in range(rows):
        values = []
        for column in ALL_COLUMNS:
            if column == "protocol_type":
                values.append(rng.choice(["tcp", "udp", "icmp"]))
            elif column == "service":
                values.append(rng.choice(services))
            elif column == "flag":
                values.append(rng.choice(["SF", "S0", "REJ"]))
            elif column == "label":
                # half normal, half a mix of attacks; one row ends with a dot like KDD99 files
                label = "normal" if i % 2 == 0 else labels[1 + i % (len(labels) - 1)]
                values.append(label + ("." if i == 1 else ""))
            elif column == "difficulty":
                values.append(str(rng.integers(1, 22)))
            else:
                values.append(f"{rng.random() * 100:.2f}")
        lines.append(",".join(values))
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def fake_files(tmp_path):
    """A fake KDDTrain+ and a fake KDDTest+ (the test file has a service the train file lacks)."""
    train = write_fake_nsl_kdd(tmp_path / "KDDTrain+.txt", rows=400, seed=1)
    test = write_fake_nsl_kdd(tmp_path / "KDDTest+.txt", rows=120, seed=2, extra_service="gopher")
    return train, test


assert set(CATEGORICAL_COLUMNS) <= set(ALL_COLUMNS)
