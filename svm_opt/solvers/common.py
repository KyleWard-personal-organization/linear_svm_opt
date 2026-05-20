from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .base import History


def decision_function(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return X @ w + b


def predict_labels(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    scores = decision_function(X, w, b)
    return np.where(scores >= 0, 1, -1)


def accuracy_score(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    return float(np.mean(predict_labels(X, w, b) == y))


def hinge_loss_values(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    margins = y * decision_function(X, w, b)
    return np.maximum(0.0, 1.0 - margins)


def primal_objective(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    lambda_value: float,
) -> float:
    return float(0.5 * np.dot(w, w) + lambda_value * np.sum(hinge_loss_values(X, y, w, b)))


def append_history(
    history: History,
    iteration: int,
    start_time: float,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    w: np.ndarray,
    b: float,
    lambda_value: float,
) -> None:
    history["iteration"].append(float(iteration))
    history["time"].append(float(time.perf_counter() - start_time))
    history["objective"].append(primal_objective(X_train, y_train, w, b, lambda_value))
    history["test_accuracy"].append(accuracy_score(X_test, y_test, w, b))


def should_record(iteration: int, record_every: int) -> bool:
    return iteration == 1 or iteration % max(1, record_every) == 0


def safe_solve(system: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(system, rhs, rcond=None)[0]


def final_history_value(history: History, key: str, fallback: Optional[float] = None) -> float:
    values = history.get(key, [])
    if values:
        return float(values[-1])
    if fallback is None:
        raise ValueError(f"History key '{key}' is empty and no fallback was provided.")
    return float(fallback)


def dual_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    return y * (X @ w) - 1.0


def dual_objective(alpha: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(alpha) - 0.5 * np.dot(w, w))


def kkt_gap(alpha: np.ndarray, gradient: np.ndarray, y: np.ndarray, c_value: float):
    eps = 1e-12
    y_gradient = -y * gradient
    i_up = ((y > 0) & (alpha < c_value - eps)) | ((y < 0) & (alpha > eps))
    i_low = ((y > 0) & (alpha > eps)) | ((y < 0) & (alpha < c_value - eps))

    if not np.any(i_up) or not np.any(i_low):
        return 0.0, None, None

    up_values = np.where(i_up, y_gradient, -np.inf)
    low_values = np.where(i_low, y_gradient, np.inf)
    i = int(np.argmax(up_values))
    j = int(np.argmin(low_values))
    gap = float(up_values[i] - low_values[j])
    return max(0.0, gap), i, j


def estimate_bias(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: np.ndarray, c_value: float) -> float:
    scores = X @ w
    breakpoints = np.where(y > 0, 1.0 - scores, -1.0 - scores)
    breakpoints = np.sort(breakpoints)
    n_positive = int(np.sum(y > 0))
    if n_positive <= 0 or n_positive >= breakpoints.size:
        return float(np.median(breakpoints))
    return float(0.5 * (breakpoints[n_positive - 1] + breakpoints[n_positive]))


def pair_coordinate_step(
    X: np.ndarray,
    y: np.ndarray,
    alpha: np.ndarray,
    w: np.ndarray,
    gradient: np.ndarray,
    i: int,
    j: int,
    c_value: float,
) -> float:
    if i == j:
        return 0.0

    yi = y[i]
    yj = y[j]
    s = yi * yj
    diff = X[i] - X[j]
    eta = float(np.dot(diff, diff))
    if eta <= 1e-14:
        return 0.0

    delta = -(gradient[i] - s * gradient[j]) / eta
    if s < 0:
        lower = max(-alpha[i], -alpha[j])
        upper = min(c_value - alpha[i], c_value - alpha[j])
    else:
        lower = max(-alpha[i], alpha[j] - c_value)
        upper = min(c_value - alpha[i], alpha[j])

    delta = float(np.clip(delta, lower, upper))
    if abs(delta) <= 1e-15:
        return 0.0

    alpha[i] += delta
    alpha[j] -= s * delta
    w += delta * yi * diff
    return abs(delta)
