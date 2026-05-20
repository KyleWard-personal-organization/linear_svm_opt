from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np


History = Dict[str, List[float]]


@dataclass
class SolverResult:
    name: str
    w: np.ndarray
    b: float
    history: History
    iterations: int
    runtime: float
    status: str
    stopping_criterion: str
    final_objective: float
    final_accuracy: float
    config: Dict[str, Any] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)


def make_history() -> History:
    return {
        "iteration": [],
        "time": [],
        "objective": [],
        "test_accuracy": [],
    }
