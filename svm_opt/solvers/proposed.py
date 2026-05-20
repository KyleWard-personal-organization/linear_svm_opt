from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .base import SolverResult, make_history
from .common import (
    append_history,
    dual_objective,
    estimate_bias,
    final_history_value,
    primal_objective,
    should_record,
)


def _kkt_gap_with_mask(
    alpha: np.ndarray,
    gradient: np.ndarray,
    y: np.ndarray,
    c_value: float,
    active_mask: np.ndarray,
) -> Tuple[float, Optional[int], Optional[int]]:
    eps = 1e-12
    y_gradient = -y * gradient
    i_up = active_mask & (((y > 0) & (alpha < c_value - eps)) | ((y < 0) & (alpha > eps)))
    i_low = active_mask & (((y > 0) & (alpha > eps)) | ((y < 0) & (alpha < c_value - eps)))

    if not np.any(i_up) or not np.any(i_low):
        return 0.0, None, None

    up_values = np.where(i_up, y_gradient, -np.inf)
    low_values = np.where(i_low, y_gradient, np.inf)
    i = int(np.argmax(up_values))
    j = int(np.argmin(low_values))
    gap = float(up_values[i] - low_values[j])
    return max(0.0, gap), i, j


def _select_working_pair_wss2(
    alpha: np.ndarray,
    gradient: np.ndarray,
    y: np.ndarray,
    q_matrix: np.ndarray,
    q_diag: np.ndarray,
    c_value: float,
    active_mask: np.ndarray,
) -> Tuple[float, Optional[int], Optional[int]]:
    eps = 1e-12
    y_gradient = -y * gradient
    i_up = active_mask & (((y > 0) & (alpha < c_value - eps)) | ((y < 0) & (alpha > eps)))
    i_low = active_mask & (((y > 0) & (alpha > eps)) | ((y < 0) & (alpha < c_value - eps)))

    if not np.any(i_up) or not np.any(i_low):
        return 0.0, None, None

    up_values = np.where(i_up, y_gradient, -np.inf)
    low_values = np.where(i_low, y_gradient, np.inf)
    i = int(np.argmax(up_values))
    j_gap = int(np.argmin(low_values))
    gap = max(0.0, float(y_gradient[i] - y_gradient[j_gap]))
    if gap <= 0.0:
        return gap, i, j_gap

    eta = q_diag[i] + q_diag - 2.0 * y[i] * y * q_matrix[i]
    decrease = np.full(alpha.shape, -np.inf)
    valid = i_low & (eta > 1e-14) & (y_gradient < y_gradient[i])
    decrease[valid] = (y_gradient[i] - y_gradient[valid]) ** 2 / eta[valid]
    if not np.any(np.isfinite(decrease)):
        return gap, i, j_gap
    return gap, i, int(np.argmax(decrease))


def _pair_step_from_gram(
    X: np.ndarray,
    y: np.ndarray,
    q_matrix: np.ndarray,
    q_diag: np.ndarray,
    alpha: np.ndarray,
    gradient: np.ndarray,
    w: np.ndarray,
    i: int,
    j: int,
    c_value: float,
) -> float:
    if i == j:
        return 0.0

    s = y[i] * y[j]
    eta = float(q_diag[i] + q_diag[j] - 2.0 * s * q_matrix[i, j])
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
    gradient += delta * (q_matrix[:, i] - s * q_matrix[:, j])
    w += delta * y[i] * (X[i] - X[j])
    return abs(delta)


def _build_active_mask(
    alpha: np.ndarray,
    gradient: np.ndarray,
    y: np.ndarray,
    c_value: float,
    full_gap: float,
    min_active: int,
    tol: float,
) -> np.ndarray:
    n_samples = alpha.size
    eps = 1e-12
    y_gradient = -y * gradient
    i_up = ((y > 0) & (alpha < c_value - eps)) | ((y < 0) & (alpha > eps))
    i_low = ((y > 0) & (alpha > eps)) | ((y < 0) & (alpha < c_value - eps))
    free = (alpha > eps) & (alpha < c_value - eps)

    mask = free.copy()
    if np.any(i_up) and np.any(i_low):
        up_max = float(np.max(y_gradient[i_up]))
        low_min = float(np.min(y_gradient[i_low]))
        margin = max(10.0 * tol, 0.2 * full_gap)
        mask |= i_up & (y_gradient >= up_max - margin)
        mask |= i_low & (y_gradient <= low_min + margin)

        if np.count_nonzero(mask) < min_active:
            up_order = np.argsort(np.where(i_up, y_gradient, -np.inf))[-min_active:]
            low_order = np.argsort(np.where(i_low, y_gradient, np.inf))[:min_active]
            mask[up_order] = True
            mask[low_order] = True

    if np.count_nonzero(mask) < 2:
        mask[:] = True
    return mask


def solve_proposed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> SolverResult:
    """KKT-guided SMO-style dual coordinate descent with conservative shrinking."""

    cfg = {
        "lambda": 1.0,
        "max_iter": 8000,
        "tol": 1e-3,
        "record_every": 20,
        "shrinking": True,
        "shrink_every": 100,
        "unshrink_every": 1000,
        "min_active": 64,
        "working_set": "wss2",
    }
    cfg.update(config or {})

    c_value = float(cfg["lambda"])
    max_iter = int(cfg["max_iter"])
    tol = float(cfg["tol"])
    record_every = int(cfg["record_every"])
    shrinking = bool(cfg["shrinking"])
    shrink_every = int(cfg["shrink_every"])
    unshrink_every = int(cfg["unshrink_every"])
    min_active = int(cfg["min_active"])
    working_set = str(cfg["working_set"]).lower()

    n_samples, n_features = X_train.shape
    if np.unique(y_train).size != 2:
        raise ValueError("Proposed solver requires binary labels.")

    signed_X = X_train * y_train[:, None]
    q_matrix = signed_X @ signed_X.T
    q_diag = np.diag(q_matrix)

    alpha = np.zeros(n_samples)
    gradient = -np.ones(n_samples)
    w = np.zeros(n_features)
    b = 0.0
    active_mask = np.ones(n_samples, dtype=bool)
    full_mask = np.ones(n_samples, dtype=bool)
    history = make_history()

    start_time = time.perf_counter()
    status = "max_iter_reached"
    current_gap = float("inf")
    full_gap = float("inf")
    max_delta = 0.0
    n_shrinks = 0
    n_unshrinks = 0

    for iteration in range(1, max_iter + 1):
        if shrinking and iteration % unshrink_every == 0:
            active_mask[:] = True
            n_unshrinks += 1

        if working_set == "wss2":
            current_gap, i, j = _select_working_pair_wss2(
                alpha,
                gradient,
                y_train,
                q_matrix,
                q_diag,
                c_value,
                active_mask,
            )
        else:
            current_gap, i, j = _kkt_gap_with_mask(alpha, gradient, y_train, c_value, active_mask)
        if current_gap <= tol or i is None or j is None:
            full_gap, i, j = _kkt_gap_with_mask(alpha, gradient, y_train, c_value, full_mask)
            if full_gap <= tol or i is None or j is None:
                status = "converged"
                break
            active_mask[:] = True
            current_gap = full_gap

        max_delta = _pair_step_from_gram(
            X_train,
            y_train,
            q_matrix,
            q_diag,
            alpha,
            gradient,
            w,
            i,
            j,
            c_value,
        )

        if should_record(iteration, record_every):
            b = estimate_bias(X_train, y_train, w, alpha, c_value)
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

        if max_delta <= 1e-15:
            full_gap, _, _ = _kkt_gap_with_mask(alpha, gradient, y_train, c_value, full_mask)
            if full_gap <= tol:
                status = "converged"
            else:
                status = "stalled"
            break

        if shrinking and iteration % shrink_every == 0:
            full_gap, _, _ = _kkt_gap_with_mask(alpha, gradient, y_train, c_value, full_mask)
            if full_gap <= tol:
                status = "converged"
                break
            new_active_mask = _build_active_mask(
                alpha,
                gradient,
                y_train,
                c_value,
                full_gap,
                min_active=min_active,
                tol=tol,
            )
            if np.count_nonzero(new_active_mask) < np.count_nonzero(active_mask):
                n_shrinks += 1
            active_mask = new_active_mask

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

    final_gap, _, _ = _kkt_gap_with_mask(alpha, gradient, y_train, c_value, full_mask)
    final_objective = primal_objective(X_train, y_train, w, b, c_value)
    return SolverResult(
        name="Proposed",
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
            "method": "kkt_guided_smo_with_conservative_shrinking",
            "kkt_gap": final_gap,
            "max_coordinate_update": max_delta,
            "dual_objective": dual_objective(alpha, w),
            "dual_variables": alpha,
            "active_set_size": int(np.count_nonzero(active_mask)),
            "n_shrinks": n_shrinks,
            "n_unshrinks": n_unshrinks,
        },
    )
