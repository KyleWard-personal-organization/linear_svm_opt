# Linear SVM Optimization Project

This repository contains the code for the MSBD5007 final project on numerical optimization methods for the soft-margin linear SVM problem.

The project implements and compares three solvers:

- **ADMM** on the primal SVM formulation.
- **BCD** on the dual SVM formulation.
- **Proposed**: KKT-guided SMO-style dual coordinate descent with conservative shrinking, periodic unshrinking, and WSS2 working-set selection.

The full default experiment can be reproduced from the project root by running:

```bash
python main.py
```

The script loads or prepares the required datasets, runs all three solvers on both datasets, and writes tables, histories, hardware information, and figures to `outputs/`.

## Problem

The project solves the soft-margin linear SVM objective

```text
min_{w,b} 1/2 ||w||^2 + lambda * sum_i max(0, 1 - y_i (x_i^T w + b)).
```

For all required experiments, the default value is:

```text
lambda = 1.0
```

The reported training objective is the primal objective above. Lower training objective values indicate better optimization of the SVM objective, although they do not always imply higher test accuracy.

## Directory Structure

```text
linear_svm_opt/
├── main.py
├── README.md
├── requirements.txt
├── final_report.md
├── data_cache/
├── outputs/
│   ├── figures/
│   ├── histories/
│   ├── tables/
│   ├── figures_explain.md
│   └── hardware.json
└── svm_opt/
    ├── data/
    ├── solvers/
    └── experiments/
```

Main components:

- `main.py`: top-level entry point.
- `svm_opt/data/`: dataset generation, loading, preprocessing, and local caching.
- `svm_opt/solvers/`: ADMM, BCD, Proposed solver implementations.
- `svm_opt/experiments/`: CLI configuration, experiment runner, evaluation, plotting, reporting, hardware collection.
- `data_cache/`: local cached datasets. It is generated automatically.
- `outputs/`: generated experiment outputs.
- `final_report.md`: English report draft based on current results.

## Installation

Required Python packages are listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The main dependencies are:

- `numpy`
- `scikit-learn`
- `matplotlib`
- `Pillow`
- `tqdm`

In our local experiments, the following Python was used successfully:

```bash
/opt/anaconda3/envs/CASSC/bin/python main.py
```

However, the project is written as a normal Python project and can be run with `python main.py` once the dependencies are available.

## Running Experiments

Run the full default experiment:

```bash
python main.py
```

Default behavior:

```text
datasets: synthetic,breast_cancer
solvers: admm,bcd,proposed
lambda: 1.0
data cache: data_cache/
outputs: outputs/
```

Useful examples:

```bash
python main.py --datasets synthetic
python main.py --datasets breast_cancer
python main.py --solvers admm,bcd
python main.py --solvers proposed
python main.py --force-refresh-data
python main.py --no-plots
```

Run a specific proposed-method configuration:

```bash
python main.py \
  --datasets breast_cancer \
  --solvers proposed \
  --proposed-max-iter 8000 \
  --proposed-tol 1e-3
```

Show all command-line options:

```bash
python main.py --help
```

## Dataset Handling

The code uses local caching.

For each dataset, the loader first checks whether a cached `.npz` file exists under `data_cache/`. If it exists, the cached file is loaded directly. If it does not exist, the dataset is generated or downloaded, then saved to the corresponding cache path.

### Synthetic Dataset

The synthetic dataset follows the required project settings:

```text
training samples: 1000
testing samples: 500
features: 50
condition number: 100
noise standard deviation: 0.05
random seed: 42
```

No standardization, normalization, or other preprocessing is applied to the synthetic dataset.

### Breast Cancer Dataset

The Breast Cancer dataset follows the required settings:

```text
dataset: Breast Cancer Wisconsin Diagnostic
task: malignant vs benign
label convention: malignant = +1, benign = -1
train/test split: 70% / 30%
random seed: 42
preprocessing: standardize using training-set mean and standard deviation only
```

The loader first tries `sklearn.datasets.load_breast_cancer`. If scikit-learn is not available, it falls back to downloading the UCI WDBC data file and then caches the processed arrays locally.

## Solvers

### ADMM

ADMM is applied to the constrained primal SVM formulation. It introduces margin variables and solves a linear system in the primal variables at each iteration.

Stopping criterion:

```text
ADMM primal and dual residuals <= absolute + relative tolerances
```

Main implementation:

```text
svm_opt/solvers/admm.py
```

### BCD

BCD is applied to the dual SVM formulation. It updates pairs of dual variables while preserving the equality constraint.

Stopping criterion:

```text
maximum KKT violation <= 1e-3
```

This solver is kept as a baseline dual coordinate descent method. It is intentionally less sophisticated than the proposed method.

Main implementation:

```text
svm_opt/solvers/bcd.py
```

### Proposed Method

The proposed method is a KKT-guided SMO-style dual coordinate descent method.

It improves over baseline BCD by using:

- KKT-guided working-set selection.
- WSS2-style second-coordinate selection.
- Conservative shrinking.
- Periodic unshrinking.
- Gram matrix precomputation.
- Incremental dual gradient updates.

Stopping criterion:

```text
maximum KKT violation <= 1e-3
```

Main implementation:

```text
svm_opt/solvers/proposed.py
```

Related CLI options:

```text
--proposed-max-iter
--proposed-tol
--no-proposed-shrinking
--proposed-shrink-every
--proposed-unshrink-every
--proposed-min-active
--proposed-working-set
```

## Outputs

After running `python main.py`, the project writes outputs to:

```text
outputs/
├── tables/
├── histories/
├── figures/
├── figures_explain.md
└── hardware.json
```

### Tables

Summary tables are stored in:

```text
outputs/tables/synthetic_summary.csv
outputs/tables/breast_cancer_summary.csv
```

Each table contains:

```text
Method
Runtime
Iterations
Final Objective Value
Test Accuracy
Status
Stopping Criterion
```

### Histories

Detailed optimization histories are stored in:

```text
outputs/histories/synthetic_histories.json
outputs/histories/breast_cancer_histories.json
```

These files include recorded objective values, test accuracies, runtimes, iterations, solver configuration, and diagnostic quantities such as KKT gap or ADMM residuals.

### Figures

Required figures are stored in:

```text
outputs/figures/
```

For each dataset, the code generates:

```text
training objective vs runtime
training objective vs iteration
test accuracy vs runtime
```

Additional log-scale diagnostic figures are stored in:

```text
outputs/figures/diagnostics/
```

### Hardware

Hardware information is stored in:

```text
outputs/hardware.json
```

This is included because the project asks for hardware information when possible, and runtime comparisons depend on the machine used.

## Current Final Results

### Synthetic Dataset

| Method | Runtime | Iterations | Final Objective | Test Accuracy | Status |
|---|---:|---:|---:|---:|---|
| ADMM | 0.1586 | 541 | 139.0409 | 0.9580 | converged |
| BCD | 2.0662 | 150 | 141.7927 | 0.9600 | max_iter_reached |
| Proposed | 1.1332 | 5928 | 139.0456 | 0.9580 | converged |

On the synthetic dataset, ADMM is the strongest method overall. It is faster and has a slightly lower final objective than Proposed. However, Proposed is much better than BCD and reaches an objective value very close to ADMM.

### Breast Cancer Dataset

| Method | Runtime | Iterations | Final Objective | Test Accuracy | Status |
|---|---:|---:|---:|---:|---|
| ADMM | 0.1491 | 1000 | 14.6321 | 0.9535 | max_iter_reached |
| BCD | 0.7829 | 150 | 17.0719 | 0.9477 | max_iter_reached |
| Proposed | 0.0965 | 705 | 14.5459 | 0.9593 | converged |

On the Breast Cancer dataset, Proposed is the best method. It has the lowest final objective, highest test accuracy, shortest runtime, and converges according to the KKT stopping rule.

## Interpretation

The proposed method does not uniformly dominate ADMM on every dataset. On the synthetic dataset, ADMM benefits from a cheap primal linear-system update because the feature dimension is moderate. Therefore, ADMM is especially efficient there.

The proposed method is still valuable because it consistently improves over BCD. On the real Breast Cancer dataset, it also outperforms ADMM. This supports the project narrative that KKT-guided working-set selection and shrinking make dual coordinate descent substantially more effective than ordinary BCD.

## Report

The current English report draft is:

```text
final_report.md
```

It includes:

- Problem formulation.
- ADMM derivation.
- BCD dual formulation and update.
- Proposed method design.
- Experimental settings.
- Tables and figures.
- Dataset-by-dataset discussion.
- Conclusion.

## Reproducibility Notes

- Run from the project root directory.
- Use `python main.py` for the default full experiment.
- Data files are cached under `data_cache/`.
- Generated results are written to `outputs/`.
- Runtime numbers may vary slightly across machines.
- `.DS_Store` files may appear on macOS and can be ignored.
