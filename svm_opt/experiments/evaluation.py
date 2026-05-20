from __future__ import annotations

from typing import Dict, List

from svm_opt.solvers.base import SolverResult


def build_summary_rows(results: Dict[str, SolverResult]) -> List[Dict[str, object]]:
    rows = []
    for result in results.values():
        rows.append(
            {
                "Method": result.name,
                "Runtime": result.runtime,
                "Iterations": result.iterations,
                "Final Objective Value": result.final_objective,
                "Test Accuracy": result.final_accuracy,
                "Status": result.status,
                "Stopping Criterion": result.stopping_criterion,
            }
        )
    return rows
