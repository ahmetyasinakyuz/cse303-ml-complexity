"""Download, inspect and split the OpenML MagicTelescope classification dataset."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from http.client import HTTPException
from urllib.request import urlopen

import numpy as np
from scipy.io import arff


ROOT = Path(__file__).resolve().parent
RAW_FILE = ROOT / "data" / "MagicTelescope.arff"
PROFILE_FILE = ROOT / "results" / "dataset_profile.json"
DATASET_URL = "https://www.openml.org/d/1120"
DOWNLOAD_URLS = (
    "https://data.openml.org/datasets/0000/1120/dataset_1120.arff",
    "https://www.openml.org/data/v1/download/54003/MagicTelescope.arff",
)
MD5 = "f6dee76810bd7211716fee7b2b0317cb"
TARGET = "class:"
FEATURES = (
    "fLength:", "fWidth:", "fSize:", "fConc:", "fConc1:",
    "fAsym:", "fM3Long:", "fM3Trans:", "fAlpha:", "fDist:",
)


def _checksum(data):
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(data)
            temp.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def _ensure_raw_file():
    if RAW_FILE.is_file() and _checksum(RAW_FILE.read_bytes()) == MD5:
        return
    errors = []
    for url in DOWNLOAD_URLS:
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
            if _checksum(data) != MD5:
                raise ValueError("OpenML MD5 mismatch")
        except (OSError, HTTPException, ValueError) as error:
            errors.append(f"{url}: {error}")
            continue
        _write_atomic(RAW_FILE, data)
        return
    raise RuntimeError("Could not obtain verified MagicTelescope v1 data. " + " | ".join(errors))


def load_data():
    """Return a float64 feature matrix (without row ID) and an array of g/h labels."""
    _ensure_raw_file()
    rows, metadata = arff.loadarff(RAW_FILE)
    if metadata.names() != ["ID", *FEATURES, TARGET]:
        raise ValueError("Unexpected MagicTelescope v1 schema")
    X = np.column_stack([rows[name] for name in FEATURES])
    y = np.char.decode(rows[TARGET], encoding="ascii")
    labels, counts = np.unique(y, return_counts=True)
    if dict(zip(labels, counts)) != {"g": 12332, "h": 6688}:
        raise ValueError("Unexpected MagicTelescope v1 target labels or counts")
    return X, y


def prepare_data():
    """Verify the source file, write a dataset profile and return the profile."""
    X, y = load_data()
    labels, counts = np.unique(y, return_counts=True)
    missing = np.isnan(X)
    profile = {
        "name": "MagicTelescope",
        "openml_id": 1120,
        "openml_version": 1,
        "source_url": DATASET_URL,
        "download_urls": DOWNLOAD_URLS,
        "raw_file_md5": MD5,
        "n_samples": len(y),
        "n_features": X.shape[1],
        "n_classes": len(labels),
        "target": TARGET,
        "class_counts": {str(label): int(n) for label, n in zip(labels, counts)},
        "class_descriptions": {"g": "gamma (signal)", "h": "hadron (background)"},
        "excluded_columns": {"ID": "OpenML row identifier"},
        "feature_names": FEATURES,
        "feature_type": "continuous numeric",
        "missing_feature_values": int(missing.sum()),
        "missing_target_values": int(np.count_nonzero(y == "?")),
        "rows_with_missing_features": int(missing.any(axis=1).sum()),
        "features": {
            name: {
                "missing": int(missing[:, column].sum()),
                "min": float(np.nanmin(X[:, column])),
                "max": float(np.nanmax(X[:, column])),
                "mean": float(np.nanmean(X[:, column])),
                "sample_std": float(np.nanstd(X[:, column], ddof=1)),
            }
            for column, name in enumerate(FEATURES)
        },
    }
    _write_atomic(PROFILE_FILE, (json.dumps(profile, indent=2, allow_nan=False) + "\n").encode())
    return profile


def _take_groups(ordered, sizes, target_rows):
    """Pick whole groups in seeded order, skipping one if it exceeds the quota."""
    chosen = np.zeros(len(ordered), dtype=bool)
    remaining = target_rows
    for position, group in enumerate(ordered):
        if remaining == 0:
            break
        if sizes[group] <= remaining:
            chosen[position] = True
            remaining -= sizes[group]
    return ordered[chosen], ordered[~chosen]


def split_indices(y, seed, percent, *, X=None):
    """Split complete feature-vector groups into a holdout and nested training sets.

    With no X, resolve the original three-argument API against the pinned dataset.
    Supply X explicitly when splitting other rows so their features define the groups.
    """
    if percent not in (20, 40, 60, 80, 100):
        raise ValueError("percent must be one of 20, 40, 60, 80 or 100")
    if X is None:
        X, source_y = load_data()
        if not np.array_equal(source_y, y):
            raise ValueError("Supply X with y when splitting data outside the source row order")
    y = np.asarray(y)
    if np.ndim(X) != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be a feature matrix with one row per label")

    _, first, row_group, sizes = np.unique(
        X, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    group_labels = y[first]
    if not np.array_equal(group_labels[row_group], y):
        raise ValueError("Identical feature vectors carry conflicting class labels")

    rng = np.random.default_rng(seed)
    # 0 denotes the holdout; 20..100 denote the first training size using a group.
    first_percent = np.full(len(sizes), 100)
    for label in np.unique(group_labels):
        ordered = rng.permutation(np.flatnonzero(group_labels == label))
        class_size = int(sizes[ordered].sum())
        holdout, pool = _take_groups(ordered, sizes, round(class_size * 0.2))
        first_percent[holdout] = 0
        pool_size = int(sizes[pool].sum())
        allocated = 0
        for fraction in (20, 40, 60, 80):
            target = round(pool_size * fraction / 100)
            chosen, pool = _take_groups(pool, sizes, target - allocated)
            first_percent[chosen] = fraction
            allocated += int(sizes[chosen].sum())

    order = rng.permutation(len(y))
    row_percent = first_percent[row_group[order]]
    return order[(row_percent > 0) & (row_percent <= percent)], order[row_percent == 0]


if __name__ == "__main__":
    result = prepare_data()
    print(f"{result['name']} | {result['n_samples']} rows | {result['n_features']} features")
    print(f"Class counts: {result['class_counts']}")
    print(f"Missing values (features / target): {result['missing_feature_values']} / "
          f"{result['missing_target_values']}")
    print(f"Profile: {PROFILE_FILE}")
