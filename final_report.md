# MSBD5007 Final Project: Linear SVM Optimization

Repository: https://github.com/KyleWard-personal-organization/linear_svm_opt

## 1. Introduction

This project studies numerical optimization algorithms for the soft-margin linear Support Vector Machine (SVM). Given training samples

$$
\{(x_i,y_i)\}_{i=1}^n,\quad x_i \in \mathbb{R}^d,\quad y_i \in \{-1,+1\},
$$

we solve the primal SVM problem

$$
\min_{w,b}\;
\frac{1}{2}\|w\|_2^2
+ \lambda \sum_{i=1}^n
\max\{0, 1 - y_i(x_i^\top w + b)\}.
$$

In all required experiments, the regularization parameter is fixed as

$$
\lambda = 1.
$$

The goal is to derive, implement, and compare three algorithms:

1. ADMM applied to the primal SVM formulation.
2. Block Coordinate Descent applied to the dual SVM formulation.
3. A proposed KKT-guided shrinking SMO-style dual coordinate descent method.

The methods are evaluated using runtime, iteration count, final training objective value, test accuracy, and stopping status.

## 2. Problem Formulation

The soft-margin linear SVM objective is

$$
f(w,b)
=
\frac{1}{2}\|w\|_2^2
+ \lambda \sum_{i=1}^n
\max\{0, 1 - y_i(x_i^\top w + b)\}.
$$

The hinge loss term

$$
\max\{0, 1 - y_i(x_i^\top w+b)\}
$$

is zero when sample \(i\) is correctly classified with margin at least one. It is positive when the sample violates the margin condition. The problem is convex but nonsmooth due to the hinge loss.

For reporting, the final training objective is always computed using the primal objective above, even for algorithms that solve the dual problem internally. Test accuracy is computed by

$$
\text{Accuracy}
=
\frac{1}{n_{\text{test}}}
\sum_{i=1}^{n_{\text{test}}}
\mathbf{1}\{\hat y_i = y_i\},
$$

where

$$
\hat y_i = \operatorname{sign}(x_i^\top w + b).
$$

## 3. ADMM Method

### 3.1 Constrained Form

Define

$$
z_i = y_i(x_i^\top w + b).
$$

Let

$$
\theta =
\begin{bmatrix}
w \\
b
\end{bmatrix},
\quad
A =
\begin{bmatrix}
y_1 x_1^\top & y_1 \\
\vdots & \vdots \\
y_n x_n^\top & y_n
\end{bmatrix}.
$$

Then \(z = A\theta\), and the primal problem can be written as

$$
\min_{\theta,z}
\frac{1}{2}\|w\|_2^2
+ \lambda \sum_{i=1}^n \max\{0,1-z_i\}
\quad
\text{s.t.}
\quad
A\theta - z = 0.
$$

The bias term \(b\) is not regularized, so the quadratic regularizer only applies to the first \(d\) components of \(\theta\).

### 3.2 Augmented Lagrangian

Using the scaled dual variable \(u\), the ADMM iterations minimize

$$
\frac{1}{2}\|w\|_2^2
+ \lambda \sum_{i=1}^n \max\{0,1-z_i\}
+ \frac{\rho}{2}\|A\theta - z + u\|_2^2.
$$

### 3.3 Update Steps

The \(\theta\)-update solves a linear system:

$$
\theta^{k+1}
=
\arg\min_\theta
\frac{1}{2}\|w\|_2^2
+ \frac{\rho}{2}\|A\theta - z^k + u^k\|_2^2.
$$

This gives

$$
(D + \rho A^\top A)\theta^{k+1}
=
\rho A^\top(z^k-u^k),
$$

where

$$
D = \operatorname{diag}(1,\ldots,1,0).
$$

The \(z\)-update is separable:

$$
z^{k+1}
=
\arg\min_z
\lambda \sum_{i=1}^n \max\{0,1-z_i\}
+ \frac{\rho}{2}\|A\theta^{k+1}-z+u^k\|_2^2.
$$

For each coordinate, this is the proximal operator of the hinge loss. Finally,

$$
u^{k+1}
=
u^k + A\theta^{k+1} - z^{k+1}.
$$

### 3.4 Stopping Criterion and Cost

The implementation uses the standard ADMM primal and dual residual stopping rule:

$$
\|r^k\|_2 \le \epsilon_{\text{pri}},
\quad
\|s^k\|_2 \le \epsilon_{\text{dual}}.
$$

The main cost is solving the \((d+1)\times(d+1)\) linear system. Since \(d=50\) for the synthetic dataset and \(d=30\) for Breast Cancer, this update is efficient.

## 4. BCD Method

### 4.1 Dual Problem

Starting from the constrained primal soft-margin SVM, the dual problem is

$$
\max_\alpha
\sum_{i=1}^n \alpha_i
- \frac{1}{2}
\left\|
\sum_{i=1}^n \alpha_i y_i x_i
\right\|_2^2
$$

subject to

$$
0 \le \alpha_i \le \lambda,
\quad i=1,\ldots,n,
$$

and

$$
\sum_{i=1}^n \alpha_i y_i = 0.
$$

Once \(\alpha\) is obtained, the primal weight vector is recovered by

$$
w = \sum_{i=1}^n \alpha_i y_i x_i.
$$

The bias \(b\) is estimated from the current margin conditions.

### 4.2 Coordinate Update

The BCD baseline updates a pair of dual variables while preserving the equality constraint

$$
\sum_i \alpha_i y_i = 0.
$$

If variables \(i\) and \(j\) are selected, the update has the form

$$
\alpha_i \leftarrow \alpha_i + \Delta,
\quad
\alpha_j \leftarrow \alpha_j - y_i y_j \Delta.
$$

The scalar \(\Delta\) is chosen by minimizing the one-dimensional quadratic dual subproblem and then clipping to satisfy the box constraints \(0 \le \alpha_i,\alpha_j \le \lambda\).

### 4.3 Stopping Criterion and Cost

The BCD implementation reports the maximum KKT violation. It stops when

$$
\text{KKT gap} \le 10^{-3}.
$$

The baseline BCD uses relatively uninformed pair selection. Therefore, many updates may be spent on pairs that do not strongly reduce the optimality violation. This is the main motivation for the proposed method.

## 5. Proposed Method

The proposed method is a KKT-guided SMO-style dual coordinate descent method with conservative shrinking, periodic unshrinking, and WSS2 working-set selection.

### 5.1 Motivation

The baseline BCD method solves the dual problem but does not aggressively choose the most useful coordinate pairs. The proposed method improves BCD by using KKT information to focus updates on variables that most strongly violate optimality.

The main idea is:

1. Maintain the dual variables \(\alpha\).
2. Maintain the primal vector \(w = \sum_i \alpha_i y_i x_i\).
3. Maintain the dual gradient efficiently.
4. Select a pair of variables based on KKT violation and expected objective improvement.
5. Apply an exact two-variable SMO update.
6. Shrink variables that appear inactive or already close to satisfying the KKT conditions.
7. Periodically unshrink to avoid removing useful variables too early.

### 5.2 KKT-Guided Working Set

For the dual SVM, the KKT conditions characterize optimality under the box constraints. Variables at the lower bound, upper bound, and inside the box have different stationarity requirements.

The proposed method identifies variables that violate these KKT conditions. The first variable is chosen from the most violating side. The second variable is selected using a WSS2-style rule, which approximates the expected dual objective improvement for possible pairs.

This is more informative than random or simple cyclic coordinate selection.

### 5.3 Conservative Shrinking

Many dual variables eventually remain at \(0\) or \(\lambda\). If they already satisfy the KKT conditions, they are unlikely to change. Conservative shrinking temporarily removes such variables from the active set.

This reduces the effective problem size in later iterations.

To avoid premature removal, the algorithm periodically performs unshrinking, restoring all variables and recomputing the full KKT violation.

### 5.4 Computational Cost

The implementation precomputes the linear kernel Gram matrix

$$
Q_{ij} = y_i y_j x_i^\top x_j.
$$

This allows fast pair updates and incremental gradient updates. The storage cost is \(O(n^2)\), which is acceptable for the required datasets. Each pair update is cheap, and shrinking reduces the number of active variables that need to be scanned.

## 6. Experimental Settings

### 6.1 Datasets

Two datasets are used.

The synthetic dataset follows the provided generation code:

- Training samples: 1000
- Test samples: 500
- Number of features: 50
- Covariance condition number: 100
- Noise standard deviation: 0.05
- Random seed: 42
- No feature standardization or normalization

The Breast Cancer Wisconsin Diagnostic dataset follows the required settings:

- Loaded from the Breast Cancer dataset source
- Malignant class labeled \(+1\)
- Benign class labeled \(-1\)
- 70% training and 30% testing split
- Random seed: 42
- Standardization using training-set mean and standard deviation only

### 6.2 Runtime Measurement

Runtime is measured using wall-clock time and includes only the optimization algorithm. Data generation, data loading, preprocessing, plotting, and result saving are excluded from the solver runtime.

### 6.3 Hardware

The experiment was run on the following hardware and software environment:

- Platform: macOS-26.2-arm64-arm-64bit
- Processor: arm
- Machine: arm64
- Python version: 3.10.16
- CPU count: 8
- Available memory: 16.0 GB

## 7. Numerical Results

### 7.1 Synthetic Dataset Summary

| Method | Runtime | Iterations | Final Objective Value | Test Accuracy | Status | Stopping Criterion |
|---|---:|---:|---:|---:|---|---|
| ADMM | 0.1586 | 541 | 139.0409 | 0.9580 | converged | ADMM residuals <= abs 0.0001 + rel 0.001 tolerances |
| BCD | 2.0662 | 150 | 141.7927 | 0.9600 | max_iter_reached | maximum KKT violation <= 0.001 |
| Proposed | 1.1332 | 5928 | 139.0456 | 0.9580 | converged | maximum KKT violation <= 0.001 |

### 7.2 Breast Cancer Dataset Summary

| Method | Runtime | Iterations | Final Objective Value | Test Accuracy | Status | Stopping Criterion |
|---|---:|---:|---:|---:|---|---|
| ADMM | 0.1491 | 1000 | 14.6321 | 0.9535 | max_iter_reached | ADMM residuals <= abs 0.0001 + rel 0.001 tolerances |
| BCD | 0.7829 | 150 | 17.0719 | 0.9477 | max_iter_reached | maximum KKT violation <= 0.001 |
| Proposed | 0.0965 | 705 | 14.5459 | 0.9593 | converged | maximum KKT violation <= 0.001 |

## 8. Required Plots

### 8.1 Synthetic Dataset

![Synthetic objective vs runtime](outputs/figures/synthetic_objective_vs_time.png)

The objective-versus-runtime plot shows that ADMM is extremely efficient on the synthetic dataset. It reaches the lowest final objective in the shortest time. Proposed is substantially better than BCD and reaches almost the same objective value as ADMM. BCD is the slowest and has the highest final objective among the three methods.

![Synthetic objective vs iteration](outputs/figures/synthetic_objective_vs_iteration.png)

The objective-versus-iteration plot should be interpreted carefully because one ADMM iteration and one SMO pair update are not equivalent. ADMM performs a more global update, while Proposed updates only two dual variables per iteration. Proposed needs many pair updates, but it eventually satisfies the KKT stopping condition and reaches an objective very close to ADMM.

![Synthetic accuracy vs runtime](outputs/figures/synthetic_accuracy_vs_time.png)

All methods reach high test accuracy on the synthetic dataset. BCD has slightly higher final accuracy, but its objective value is worse. This is not contradictory, since the SVM objective optimizes margin and hinge loss rather than test accuracy directly.

### 8.2 Breast Cancer Dataset

![Breast Cancer objective vs runtime](outputs/figures/breast_cancer_objective_vs_time.png)

On the Breast Cancer dataset, Proposed is the strongest method. It reaches the lowest final objective and also has the shortest runtime. ADMM is competitive but does not satisfy its stopping criterion within the default iteration limit. BCD is clearly weaker.

![Breast Cancer objective vs iteration](outputs/figures/breast_cancer_objective_vs_iteration.png)

The proposed method converges in 705 pair updates. The primal objective may be nonmonotone at early iterations because the method optimizes the dual problem while the plot reports the primal objective. The final objective, however, is the best among all methods.

![Breast Cancer accuracy vs runtime](outputs/figures/breast_cancer_accuracy_vs_time.png)

Proposed also obtains the best final test accuracy on Breast Cancer. This supports the optimization result: the proposed method improves both the objective value and predictive performance for this dataset.

## 9. Discussion

### 9.1 Dataset-by-Dataset Comparison

The proposed method does not uniformly dominate ADMM on every dataset. This is an important observation rather than a failure of the method. The project requires a new algorithm to be designed, implemented, and compared with the two baseline methods under the same settings. The numerical results show that the proposed method is a strong improvement over the BCD baseline and is the best method on the Breast Cancer dataset, while ADMM remains slightly better on the synthetic dataset.

On the synthetic dataset, ADMM performs best overall. It reaches a final objective value of 139.0409 in 0.1586 seconds and satisfies its stopping criterion. The proposed method reaches a very close final objective value of 139.0456 and also converges, but it needs 1.1332 seconds and 5928 pair updates. Thus, on this dataset, ADMM is both faster and marginally better in objective value.

This behavior is consistent with the structure of the synthetic problem. The synthetic dataset has 1000 training samples and 50 features. For ADMM, the main update solves a linear system of size roughly \((d+1)\times(d+1)\), which is only \(51\times 51\). Therefore, each ADMM iteration is relatively cheap while still updating the whole primal vector \(w\) and bias \(b\) globally. In contrast, the proposed SMO-style method updates only two dual variables per iteration. Even with KKT-guided selection, WSS2, and shrinking, many pair updates are needed to reach the KKT tolerance. This explains why ADMM has an advantage on the synthetic dataset.

However, the proposed method is still much better than BCD on the synthetic dataset. BCD ends with objective value 141.7927 and does not satisfy the KKT stopping criterion, while the proposed method reaches 139.0456 and converges. Therefore, the proposed method successfully improves the dual coordinate descent baseline, even though ADMM remains the best method for this particular synthetic setting.

On the Breast Cancer dataset, the ranking changes. The proposed method achieves the lowest final objective value, 14.5459, the highest test accuracy, 0.9593, and the shortest runtime, 0.0965 seconds. ADMM reaches a competitive objective value of 14.6321, but it does not satisfy the ADMM residual stopping criterion within the default 1000 iterations. BCD is clearly weaker, with objective value 17.0719 and no KKT convergence.

The Breast Cancer dataset has fewer training samples and 30 features after preprocessing. In this setting, the KKT-guided dual strategy is more effective. The proposed method can focus on the most informative support-vector candidates, remove less useful variables through shrinking, and converge with only 705 pair updates. This makes the proposed method faster than both baselines and also better in objective value and test accuracy.

Overall, the dataset-specific comparison is:

- Synthetic: ADMM is best; Proposed is close to ADMM and clearly better than BCD.
- Breast Cancer: Proposed is best; it outperforms both ADMM and BCD.
- BCD: consistently weaker as an optimizer, mainly because its coordinate selection is less informative.

### 9.2 Effectiveness of the Proposed Method

The proposed method improves substantially over BCD.

On the synthetic dataset, Proposed reduces the final objective from BCD's 141.7927 to 139.0456 and reaches the KKT stopping tolerance. Its final objective is almost identical to ADMM's 139.0409, although ADMM is faster.

On Breast Cancer, Proposed is the best method in all main metrics:

- Lowest final objective
- Highest test accuracy
- Shortest runtime
- Converged KKT status

This supports the design idea that KKT-guided pair selection, WSS2 working-set selection, and shrinking make dual coordinate descent much more effective than the baseline BCD method.

### 9.3 Why Accuracy and Objective May Differ

The synthetic dataset shows that BCD has slightly higher test accuracy than ADMM and Proposed, even though its objective value is worse. This can happen because test accuracy is a discrete metric, while the SVM objective is a continuous margin-based training objective.

A model with a slightly worse training objective may classify a few more test points correctly, especially when the dataset is close to linearly separable. Therefore, objective value is the primary metric for optimization performance, while accuracy is a useful predictive metric.

### 9.4 Nonmonotonicity in Dual Methods

For BCD and Proposed, the optimization is performed in the dual problem. The reported plots show the primal objective value computed from the current \(w\) and \(b\). Therefore, the primal objective curve does not have to be monotone at every recorded iteration.

This explains the early spikes or small fluctuations in some curves. The final objective value, KKT gap, and stopping status are more important for judging convergence.

## 10. Conclusion

This project implemented and compared three optimization methods for soft-margin linear SVM.

ADMM is a strong primal method and performs particularly well on the synthetic dataset. BCD is a useful dual baseline but is limited by relatively uninformed coordinate selection. The proposed method improves the dual coordinate descent approach using KKT-guided working-set selection, WSS2 pair choice, conservative shrinking, and periodic unshrinking.

The final results show that the proposed method is clearly better than BCD on both datasets. On Breast Cancer, it also outperforms ADMM in final objective value, test accuracy, and runtime. On the synthetic dataset, ADMM remains slightly faster and has a marginally lower objective, but Proposed reaches almost the same objective and satisfies the KKT stopping condition.

Overall, the proposed method is an effective improvement over standard BCD and provides competitive or superior numerical performance for the required SVM experiments.

## Appendix: Diagnostic Log-Scale Plots

The following log-scale plots are not part of the required plot list, but they help visualize early objective decrease and convergence behavior.

![Synthetic objective vs runtime log scale](outputs/figures/diagnostics/synthetic_objective_vs_time_log.png)

![Synthetic objective vs iteration log scale](outputs/figures/diagnostics/synthetic_objective_vs_iteration_log.png)

![Breast Cancer objective vs runtime log scale](outputs/figures/diagnostics/breast_cancer_objective_vs_time_log.png)

![Breast Cancer objective vs iteration log scale](outputs/figures/diagnostics/breast_cancer_objective_vs_iteration_log.png)
