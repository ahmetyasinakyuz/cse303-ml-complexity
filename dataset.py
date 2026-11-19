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
from sklearn.model_selection import train_test_split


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


def split_indices(y, seed, percent):
    """Reserve a stratified test set and select a nested fraction of the training pool."""
    if percent not in (20, 40, 60, 80, 100):
        raise ValueError("percent must be one of 20, 40, 60, 80 or 100")
    pool, test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed
    )
    if percent == 100:
        return pool, test

    # The pool is already shuffled. The first k members of each class therefore
    # form a reproducible random sample nested in the sample at the next size.
    gamma = y[pool] == "g"
    size = round(len(pool) * percent / 100)
    n_gamma = round(size * int(gamma.sum()) / len(pool))
    keep = np.zeros(len(pool), dtype=bool)
    keep[np.flatnonzero(gamma)[:n_gamma]] = True
    keep[np.flatnonzero(~gamma)[:size - n_gamma]] = True
    return pool[keep], test


if __name__ == "__main__":
    result = prepare_data()
    print(f"{result['name']} | {result['n_samples']} rows | {result['n_features']} features")
    print(f"Class counts: {result['class_counts']}")
    print(f"Missing values (features / target): {result['missing_feature_values']} / "
          f"{result['missing_target_values']}")
    print(f"Profile: {PROFILE_FILE}")
