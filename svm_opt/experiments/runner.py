from __future__ import annotations

from typing import Dict

from svm_opt.data import load_dataset
from svm_opt.solvers import get_solver, normalize_solver_name
from svm_opt.solvers.base import SolverResult

from .config import ExperimentConfig
from .hardware import save_hardware_info
from .plotting import plot_required_figures
from .reporting import save_histories, save_summary_table


def _dataset_config(config: ExperimentConfig, dataset_name: str):
    key = dataset_name.strip().lower().replace("-", "_")
    if key == "synthetic":
        return config.synthetic_config
    if key in {"breast", "breast_cancer", "wdbc"}:
        return config.breast_cancer_config
    return {}


def run_project(config: ExperimentConfig):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    save_hardware_info(config.output_dir)

    all_results: Dict[str, Dict[str, SolverResult]] = {}
    for dataset_name in config.datasets:
        if not config.quiet:
            print(f"\n[experiment] dataset={dataset_name}")
        dataset = load_dataset(
            dataset_name,
            data_dir=config.data_dir,
            force_refresh=config.force_refresh_data,
            config=_dataset_config(config, dataset_name),
            quiet=config.quiet,
        )

        dataset_results: Dict[str, SolverResult] = {}
        for solver_name in config.solvers:
            solver_key = normalize_solver_name(solver_name)
            solver = get_solver(solver_key)
            solver_config = dict(config.solver_configs.get(solver_key, {}))
            solver_config["lambda"] = config.lambda_value

            if not config.quiet:
                print(f"[experiment] running solver={solver_key}")
            result = solver(
                dataset.X_train,
                dataset.y_train,
                dataset.X_test,
                dataset.y_test,
                solver_config,
            )
            dataset_results[solver_key] = result
            if not config.quiet:
                print(
                    "[experiment] "
                    f"{result.name}: objective={result.final_objective:.6g}, "
                    f"accuracy={result.final_accuracy:.4f}, "
                    f"runtime={result.runtime:.3f}s, "
                    f"iterations={result.iterations}, "
                    f"status={result.status}"
                )

        summary_path = save_summary_table(dataset.name, dataset_results, config.output_dir)
        history_path = save_histories(dataset.name, dataset_results, config.output_dir)
        figure_paths = []
        if config.make_plots:
            figure_paths = plot_required_figures(dataset.name, dataset_results, config.output_dir)

        if not config.quiet:
            print(f"[output] summary: {summary_path}")
            print(f"[output] histories: {history_path}")
            for figure_path in figure_paths:
                print(f"[output] figure: {figure_path}")

        all_results[dataset.name] = dataset_results

    return all_results
