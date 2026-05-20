from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from .base import SolverResult, make_history
from .common import append_history, final_history_value, primal_objective, safe_solve, should_record


def _hinge_prox(v: np.ndarray, threshold: float) -> np.ndarray:
    z = np.empty_like(v)
    z[v > 1.0] = v[v > 1.0]
    low = v < 1.0 - threshold
    z[low] = v[low] + threshold
    middle = ~(low | (v > 1.0))
    z[middle] = 1.0
    return z


def solve_admm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> SolverResult:
    cfg = {
        "lambda": 1.0,
        "rho": 1.0,
        "max_iter": 1000,
        "abstol": 1e-4,
        "reltol": 1e-3,
        "record_every": 5,
    }
    cfg.update(config or {})

    lambda_value = float(cfg["lambda"])
    rho = float(cfg["rho"])
    max_iter = int(cfg["max_iter"])
    abstol = float(cfg.get("abstol", cfg.get("tol", 1e-4)))
    reltol = float(cfg["reltol"])
    record_every = int(cfg["record_every"])

    n_samples, n_features = X_train.shape
    A = np.column_stack((X_train * y_train[:, None], y_train))
    regularizer = np.diag(np.r_[np.ones(n_features), 0.0])
    system = regularizer + rho * (A.T @ A)
    system += 1e-10 * np.eye(n_features + 1)
    theta_solve = safe_solve(system, rho * A.T)

    theta = np.zeros(n_features + 1)
    z = np.zeros(n_samples)
    u = np.zeros(n_samples)
    history = make_history()

    start_time = time.perf_counter()
    status = "max_iter_reached"
    r_norm = float("inf")
    s_norm = float("inf")

    for iteration in range(1, max_iter + 1):
        z_old = z.copy()
        theta = theta_solve @ (z - u)
        A_theta = A @ theta
        z = _hinge_prox(A_theta + u, lambda_value / rho)
        u = u + A_theta - z

        r_norm = float(np.linalg.norm(A_theta - z))
        s_norm = float(rho * np.linalg.norm(A.T @ (z - z_old)))
        eps_primal = float(
            np.sqrt(n_samples) * abstol + reltol * max(np.linalg.norm(A_theta), np.linalg.norm(z))
        )
        eps_dual = float(
            np.sqrt(n_features + 1) * abstol + reltol * np.linalg.norm(rho * A.T @ u)
        )

        w = theta[:-1]
        b = float(theta[-1])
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
                lambda_value,
            )

        if r_norm <= eps_primal and s_norm <= eps_dual:
            status = "converged"
            break

    runtime = time.perf_counter() - start_time
    w = theta[:-1]
    b = float(theta[-1])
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
            lambda_value,
        )

    final_objective = primal_objective(X_train, y_train, w, b, lambda_value)
    return SolverResult(
        name="ADMM",
        w=w,
        b=b,
        history=history,
        iterations=iteration,
        runtime=float(runtime),
        status=status,
        stopping_criterion=f"ADMM residuals <= abs {abstol} + rel {reltol} tolerances",
        final_objective=final_objective,
        final_accuracy=final_history_value(history, "test_accuracy"),
        config=cfg,
        extras={
            "primal_residual": r_norm,
            "dual_residual": s_norm,
            "eps_primal": eps_primal,
            "eps_dual": eps_dual,
        },
    )
