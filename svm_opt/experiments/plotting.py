from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

from svm_opt.solvers.base import SolverResult


COLORS = {
    "ADMM": "#2563eb",
    "BCD": "#16a34a",
    "Proposed": "#dc2626",
}


def plot_required_figures(dataset_name: str, results: Dict[str, SolverResult], output_dir: Path):
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    generated.append(
        _plot_lines(
            results,
            x_key="time",
            y_key="objective",
            title=f"{dataset_name}: training objective vs runtime",
            x_label="Runtime (seconds)",
            y_label="Training objective",
            path=figure_dir / f"{dataset_name}_objective_vs_time.png",
        )
    )
    generated.append(
        _plot_lines(
            results,
            x_key="iteration",
            y_key="objective",
            title=f"{dataset_name}: training objective vs iteration",
            x_label="Iteration",
            y_label="Training objective",
            path=figure_dir / f"{dataset_name}_objective_vs_iteration.png",
        )
    )
    generated.append(
        _plot_lines(
            results,
            x_key="time",
            y_key="test_accuracy",
            title=f"{dataset_name}: test accuracy vs runtime",
            x_label="Runtime (seconds)",
            y_label="Test accuracy",
            path=figure_dir / f"{dataset_name}_accuracy_vs_time.png",
        )
    )
    generated.append(
        _plot_lines(
            results,
            x_key="time",
            y_key="objective",
            title=f"{dataset_name}: training objective vs runtime (log scale)",
            x_label="Runtime (seconds)",
            y_label="Training objective",
            path=figure_dir / "diagnostics" / f"{dataset_name}_objective_vs_time_log.png",
            y_scale="log",
        )
    )
    generated.append(
        _plot_lines(
            results,
            x_key="iteration",
            y_key="objective",
            title=f"{dataset_name}: training objective vs iteration (log scale)",
            x_label="Iteration",
            y_label="Training objective",
            path=figure_dir / "diagnostics" / f"{dataset_name}_objective_vs_iteration_log.png",
            y_scale="log",
        )
    )
    return generated


def _plot_lines(
    results: Dict[str, SolverResult],
    x_key: str,
    y_key: str,
    title: str,
    x_label: str,
    y_label: str,
    path: Path,
    y_scale: str = "linear",
) -> Path:
    return _plot_with_matplotlib(results, x_key, y_key, title, x_label, y_label, path, y_scale)


def _plot_with_matplotlib(
    results: Dict[str, SolverResult],
    x_key: str,
    y_key: str,
    title: str,
    x_label: str,
    y_label: str,
    path: Path,
    y_scale: str = "linear",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    output_dir = path.parent.parent.parent if path.parent.name == "diagnostics" else path.parent.parent
    cache_dir = output_dir / ".matplotlib_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=180)
    for result in results.values():
        x_values = result.history[x_key]
        y_values = result.history[y_key]
        color = COLORS.get(result.name)
        ax.plot(
            x_values,
            y_values,
            label=result.name,
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=3.0,
            markevery=max(1, len(x_values) // 12),
        )
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if y_key == "test_accuracy":
        ax.set_ylim(0.0, 1.02)
    if y_scale == "log":
        ax.set_yscale("log")
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.35)
    ax.legend(frameon=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
