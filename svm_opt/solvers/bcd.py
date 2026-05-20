from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from .base import SolverResult, make_history
from .common import (
    append_history,
    dual_gradient,
    dual_objective,
    estimate_bias,
    final_history_value,
    kkt_gap,
    primal_objective,
    should_record,
)


def solve_bcd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> SolverResult:
    cfg = {
        "lambda": 1.0,
        "max_iter": 150,
        "tol": 1e-3,
        "record_every": 1,
        "random_seed": 42,
        "updates_per_iter": None,
    }
    cfg.update(config or {})

    c_value = float(cfg["lambda"])
    max_iter = int(cfg["max_iter"])
    tol = float(cfg["tol"])
    record_every = int(cfg["record_every"])
    rng = np.random.default_rng(int(cfg["random_seed"]))

    n_samples, n_features = X_train.shape
    updates_per_iter = cfg["updates_per_iter"]
    if updates_per_iter is None:
        updates_per_iter = n_samples
    updates_per_iter = int(updates_per_iter)

    positive_idx = np.where(y_train > 0)[0]
    negative_idx = np.where(y_train < 0)[0]
    if positive_idx.size == 0 or negative_idx.size == 0:
        raise ValueError("BCD requires both positive and negative labels.")

    alpha = np.zeros(n_samples)
    w = np.zeros(n_features)
    b = 0.0
    history = make_history()

    start_time = time.perf_counter()
    status = "max_iter_reached"
    max_delta = float("inf")
    current_gap = float("inf")

    for iteration in range(1, max_iter + 1):
        max_delta = 0.0
        order = rng.permutation(n_samples)
        for update_id in range(updates_per_iter):
            i = int(order[update_id % n_samples])
            if y_train[i] > 0:
                j = int(negative_idx[rng.integers(0, negative_idx.size)])
            else:
                j = int(positive_idx[rng.integers(0, positive_idx.size)])

            yi = y_train[i]
            yj = y_train[j]
            s = yi * yj
            diff = X_train[i] - X_train[j]
            eta = float(np.dot(diff, diff))
            if eta <= 1e-14:
                continue

            grad_i = float(yi * np.dot(X_train[i], w) - 1.0)
            grad_j = float(yj * np.dot(X_train[j], w) - 1.0)
            delta = -(grad_i - s * grad_j) / eta

            lower = max(-alpha[i], -alpha[j] if s < 0 else alpha[j] - c_value)
            upper = min(c_value - alpha[i], c_value - alpha[j] if s < 0 else alpha[j])
            delta = float(np.clip(delta, lower, upper))
            if abs(delta) <= 1e-15:
                continue

            alpha[i] += delta
            alpha[j] -= s * delta
            w += delta * yi * diff
            max_delta = max(max_delta, abs(delta))

        b = estimate_bias(X_train, y_train, w, alpha, c_value)
        gradient = dual_gradient(X_train, y_train, w)
        current_gap, _, _ = kkt_gap(alpha, gradient, y_train, c_value)
        if should_record(iteration, record_every):
            append_history(
                history,
                iteration,
                start_time,
                X_train,
                y_train,
                X_test,
                y_test,
                w,
                b,
                c_value,
            )

        if current_gap <= tol:
            status = "converged"
            break

    runtime = time.perf_counter() - start_time
    b = estimate_bias(X_train, y_train, w, alpha, c_value)
    if not history["iteration"] or int(history["iteration"][-1]) != iteration:
        append_history(
            history,
            iteration,
            start_time,
            X_train,
            y_train,
            X_test,
            y_test,
            w,
            b,
            c_value,
        )

    final_objective = primal_objective(X_train, y_train, w, b, c_value)
    return SolverResult(
        name="BCD",
        w=w,
        b=float(b),
        history=history,
        iterations=iteration,
        runtime=float(runtime),
        status=status,
        stopping_criterion=f"maximum KKT violation <= {tol}",
        final_objective=final_objective,
        final_accuracy=final_history_value(history, "test_accuracy"),
        config=cfg,
        extras={
            "kkt_gap": current_gap,
            "max_coordinate_update": max_delta,
            "dual_objective": dual_objective(alpha, w),
            "dual_variables": alpha,
        },
    )
