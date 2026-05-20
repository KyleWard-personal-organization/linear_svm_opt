from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .loaders import DatasetBundle


DEFAULT_SYNTHETIC_CONFIG = {
    "n_train": 1000,
    "n_test": 500,
    "d": 50,
    "condition_number": 100.0,
    "noise_std": 0.05,
    "random_seed": 42,
}


def generate_synthetic_svm_data(
    n_train=1000,
    n_test=500,
    d=50,
    condition_number=100.0,
    noise_std=0.05,
    random_seed=42,
):
    rng = np.random.default_rng(random_seed)
    G = rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(G)
    eigenvalues = np.logspace(0, -np.log10(condition_number), d)
    Sigma_sqrt = Q @ np.diag(np.sqrt(eigenvalues))
    w_true = rng.normal(size=d)
    w_true /= np.linalg.norm(w_true)

    def sample_data(n):
        Z = rng.normal(size=(n, d))
        X = Z @ Sigma_sqrt.T
        scores = X @ w_true + noise_std * rng.normal(size=n)
        y = np.where(scores >= 0, 1, -1)
        return X, y

    X_train, y_train = sample_data(n_train)
    X_test, y_test = sample_data(n_test)
    return X_train, y_train, X_test, y_test, w_true


def _cache_path(data_dir: Path, config: Dict[str, Any]) -> Path:
    return (
        data_dir
        / "synthetic"
        / (
            f"n{config['n_train']}_test{config['n_test']}_d{config['d']}"
            f"_cond{config['condition_number']}_noise{config['noise_std']}"
            f"_seed{config['random_seed']}.npz"
        )
    )


def _read_cached_dataset(path: Path) -> DatasetBundle:
    with np.load(path, allow_pickle=False) as data:
        metadata = {
            "source": "generated",
            "standardized": False,
            "w_true_available": True,
        }
        return DatasetBundle(
            name="synthetic",
            X_train=data["X_train"],
            y_train=data["y_train"],
            X_test=data["X_test"],
            y_test=data["y_test"],
            cache_path=path,
            metadata=metadata,
        )


def load_synthetic_dataset(
    data_dir: Path,
    force_refresh: bool = False,
    config: Optional[Dict[str, Any]] = None,
    quiet: bool = False,
) -> DatasetBundle:
    cfg = dict(DEFAULT_SYNTHETIC_CONFIG)
    cfg.update(config or {})
    path = _cache_path(data_dir, cfg)

    if path.exists() and not force_refresh:
        if not quiet:
            print(f"[data] synthetic: loading local cache {path}")
        return _read_cached_dataset(path)

    if not quiet:
        print(f"[data] synthetic: cache not found, generating dataset at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_test, y_test, w_true = generate_synthetic_svm_data(**cfg)
    np.savez_compressed(
        path,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        w_true=w_true,
    )
    return _read_cached_dataset(path)
