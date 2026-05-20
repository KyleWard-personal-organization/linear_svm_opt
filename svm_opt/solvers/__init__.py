from .admm import solve_admm
from .bcd import solve_bcd
from .base import SolverResult
from .proposed import solve_proposed

_SOLVERS = {
    "admm": solve_admm,
    "bcd": solve_bcd,
    "proposed": solve_proposed,
}

_DISPLAY_NAMES = {
    "admm": "ADMM",
    "bcd": "BCD",
    "proposed": "Proposed",
}

_ALIASES = {
    "alternating_direction_method_of_multipliers": "admm",
    "block_coordinate_descent": "bcd",
    "smo": "bcd",
    "new": "proposed",
    "extra": "proposed",
    "subgradient": "proposed",
}


def normalize_solver_name(solver_name):
    key = solver_name.strip().lower()
    return _ALIASES.get(key, key)


def get_solver(solver_name):
    key = normalize_solver_name(solver_name)
    if key not in _SOLVERS:
        available = ", ".join(sorted(_SOLVERS))
        raise ValueError(f"Unknown solver '{solver_name}'. Available solvers: {available}.")
    return _SOLVERS[key]


def get_solver_display_name(solver_name):
    key = normalize_solver_name(solver_name)
    return _DISPLAY_NAMES.get(key, solver_name)


def available_solvers():
    return tuple(sorted(_SOLVERS))


__all__ = [
    "SolverResult",
    "available_solvers",
    "get_solver",
    "get_solver_display_name",
    "solve_admm",
    "solve_bcd",
    "solve_proposed",
]
