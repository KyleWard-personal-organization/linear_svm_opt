from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from svm_opt.solvers.base import SolverResult

from .evaluation import build_summary_rows


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


def save_summary_table(dataset_name: str, results: Dict[str, SolverResult], output_dir: Path) -> Path:
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    path = table_dir / f"{dataset_name}_summary.csv"
    rows = build_summary_rows(results)
    fieldnames = [
        "Method",
        "Runtime",
        "Iterations",
        "Final Objective Value",
        "Test Accuracy",
        "Status",
        "Stopping Criterion",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def save_histories(dataset_name: str, results: Dict[str, SolverResult], output_dir: Path) -> Path:
    history_dir = output_dir / "histories"
    history_dir.mkdir(parents=True, exist_ok=True)
    path = history_dir / f"{dataset_name}_histories.json"
    payload = {}
    for key, result in results.items():
        payload[key] = {
            "name": result.name,
            "history": result.history,
            "iterations": result.iterations,
            "runtime": result.runtime,
            "status": result.status,
            "stopping_criterion": result.stopping_criterion,
            "final_objective": result.final_objective,
            "final_accuracy": result.final_accuracy,
            "config": result.config,
            "extras": {
                k: v for k, v in result.extras.items() if k != "dual_variables"
            },
        }
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
    return path
