from __future__ import annotations

import csv
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .loaders import DatasetBundle


DEFAULT_BREAST_CANCER_CONFIG = {
    "random_seed": 42,
    "test_size": 0.3,
}

UCI_WDBC_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "breast-cancer-wisconsin/wdbc.data"
)


def _cache_path(data_dir: Path, config: Dict[str, Any]) -> Path:
    return (
        data_dir
        / "breast_cancer"
        / f"wdbc_seed{config['random_seed']}_test{config['test_size']}.npz"
    )


def _download_with_progress(url: str, destination: Path, quiet: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"[data] breast_cancer: downloading {url}")

    with urllib.request.urlopen(url, timeout=30) as response:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk_size = 64 * 1024
        with destination.open("wb") as handle:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if not quiet and total:
                    pct = 100.0 * downloaded / total
                    print(f"\r[data] breast_cancer: download {pct:5.1f}%", end="")
    if not quiet:
        print()


def _load_from_sklearn() -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()
    X = data.data.astype(float)
    y = np.where(data.target == 0, 1, -1)
    return X, y


def _load_from_uci(data_dir: Path, quiet: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    raw_path = data_dir / "breast_cancer" / "wdbc.data"
    if not raw_path.exists():
        _download_with_progress(UCI_WDBC_URL, raw_path, quiet=quiet)

    rows = []
    labels = []
    with raw_path.open("r", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            labels.append(1 if row[1] == "M" else -1)
            rows.append([float(value) for value in row[2:]])
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int)


def _stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    random_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from sklearn.model_selection import train_test_split

        return train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_seed,
            stratify=y,
        )
    except ImportError:
        rng = np.random.default_rng(random_seed)
        train_idx = []
        test_idx = []
        for label in np.unique(y):
            label_idx = np.where(y == label)[0]
            rng.shuffle(label_idx)
            n_test = int(np.ceil(test_size * label_idx.size))
            test_idx.extend(label_idx[:n_test])
            train_idx.extend(label_idx[n_test:])
        train_idx = np.asarray(train_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def load_breast_cancer_binary(
    data_dir: Path,
    random_seed: int = 42,
    test_size: float = 0.3,
    quiet: bool = False,
):
    try:
        if not quiet:
            print("[data] breast_cancer: loading through scikit-learn")
        X, y = _load_from_sklearn()
    except ImportError:
        if not quiet:
            print("[data] breast_cancer: scikit-learn unavailable, using UCI download fallback")
        X, y = _load_from_uci(data_dir, quiet=quiet)

    X_train, X_test, y_train, y_test = _stratified_split(
        X,
        y,
        test_size=test_size,
        random_seed=random_seed,
    )

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    return X_train, y_train, X_test, y_test


def _read_cached_dataset(path: Path) -> DatasetBundle:
    with np.load(path, allow_pickle=False) as data:
        metadata = {
            "source": "scikit-learn or UCI WDBC fallback",
            "standardized": True,
            "label_positive": "malignant",
            "label_negative": "benign",
        }
        return DatasetBundle(
            name="breast_cancer",
            X_train=data["X_train"],
            y_train=data["y_train"],
            X_test=data["X_test"],
            y_test=data["y_test"],
            cache_path=path,
            metadata=metadata,
        )


def load_breast_cancer_dataset(
    data_dir: Path,
    force_refresh: bool = False,
    config: Optional[Dict[str, Any]] = None,
    quiet: bool = False,
) -> DatasetBundle:
    cfg = dict(DEFAULT_BREAST_CANCER_CONFIG)
    cfg.update(config or {})
    path = _cache_path(data_dir, cfg)

    if path.exists() and not force_refresh:
        if not quiet:
            print(f"[data] breast_cancer: loading local cache {path}")
        return _read_cached_dataset(path)

    if not quiet:
        print(f"[data] breast_cancer: cache not found, preparing dataset at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_test, y_test = load_breast_cancer_binary(
        data_dir=data_dir,
        random_seed=cfg["random_seed"],
        test_size=cfg["test_size"],
        quiet=quiet,
    )
    np.savez_compressed(
        path,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    return _read_cached_dataset(path)
