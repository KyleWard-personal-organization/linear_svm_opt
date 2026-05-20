from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class ExperimentConfig:
    datasets: List[str]
    solvers: List[str]
    lambda_value: float
    data_dir: Path
    output_dir: Path
    force_refresh_data: bool
    make_plots: bool
    quiet: bool
    synthetic_config: Dict
    breast_cancer_config: Dict
    solver_configs: Dict[str, Dict]


def _csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args(argv=None) -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Run linear soft-margin SVM optimization experiments."
    )
    parser.add_argument("--datasets", default="synthetic,breast_cancer")
    parser.add_argument("--solvers", default="admm,bcd,proposed")
    parser.add_argument("--lambda", dest="lambda_value", type=float, default=1.0)
    parser.add_argument("--data-dir", default="data_cache")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--force-refresh-data", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    parser.add_argument("--synthetic-n-train", type=int, default=1000)
    parser.add_argument("--synthetic-n-test", type=int, default=500)
    parser.add_argument("--synthetic-d", type=int, default=50)
    parser.add_argument("--synthetic-condition-number", type=float, default=100.0)
    parser.add_argument("--synthetic-noise-std", type=float, default=0.05)
    parser.add_argument("--synthetic-random-seed", type=int, default=42)
    parser.add_argument("--breast-cancer-random-seed", type=int, default=42)
    parser.add_argument("--breast-cancer-test-size", type=float, default=0.3)

    parser.add_argument("--record-every", type=int, default=5)
    parser.add_argument("--admm-max-iter", type=int, default=1000)
    parser.add_argument("--admm-tol", type=float, default=None)
    parser.add_argument("--admm-abstol", type=float, default=1e-4)
    parser.add_argument("--admm-reltol", type=float, default=1e-3)
    parser.add_argument("--admm-rho", type=float, default=1.0)
    parser.add_argument("--bcd-max-iter", type=int, default=150)
    parser.add_argument("--bcd-tol", type=float, default=1e-3)
    parser.add_argument("--bcd-random-seed", type=int, default=42)
    parser.add_argument("--bcd-updates-per-iter", type=int, default=0)
    parser.add_argument("--proposed-max-iter", type=int, default=8000)
    parser.add_argument("--proposed-tol", type=float, default=1e-3)
    parser.add_argument("--no-proposed-shrinking", action="store_true")
    parser.add_argument("--proposed-shrink-every", type=int, default=100)
    parser.add_argument("--proposed-unshrink-every", type=int, default=1000)
    parser.add_argument("--proposed-min-active", type=int, default=64)
    parser.add_argument("--proposed-working-set", default="wss2")

    args = parser.parse_args(argv)
    datasets = _csv_list(args.datasets)
    solvers = _csv_list(args.solvers)
    common = {"lambda": args.lambda_value, "record_every": args.record_every}
    admm_abstol = args.admm_abstol if args.admm_tol is None else args.admm_tol

    return ExperimentConfig(
        datasets=datasets,
        solvers=solvers,
        lambda_value=args.lambda_value,
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        force_refresh_data=args.force_refresh_data,
        make_plots=not args.no_plots,
        quiet=args.quiet,
        synthetic_config={
            "n_train": args.synthetic_n_train,
            "n_test": args.synthetic_n_test,
            "d": args.synthetic_d,
            "condition_number": args.synthetic_condition_number,
            "noise_std": args.synthetic_noise_std,
            "random_seed": args.synthetic_random_seed,
        },
        breast_cancer_config={
            "random_seed": args.breast_cancer_random_seed,
            "test_size": args.breast_cancer_test_size,
        },
        solver_configs={
            "admm": {
                **common,
                "max_iter": args.admm_max_iter,
                "abstol": admm_abstol,
                "reltol": args.admm_reltol,
                "rho": args.admm_rho,
            },
            "bcd": {
                **common,
                "max_iter": args.bcd_max_iter,
                "tol": args.bcd_tol,
                "random_seed": args.bcd_random_seed,
                "updates_per_iter": None
                if args.bcd_updates_per_iter <= 0
                else args.bcd_updates_per_iter,
                "record_every": 1,
            },
            "proposed": {
                **common,
                "max_iter": args.proposed_max_iter,
                "tol": args.proposed_tol,
                "shrinking": not args.no_proposed_shrinking,
                "shrink_every": args.proposed_shrink_every,
                "unshrink_every": args.proposed_unshrink_every,
                "min_active": args.proposed_min_active,
                "working_set": args.proposed_working_set,
            },
        },
    )
