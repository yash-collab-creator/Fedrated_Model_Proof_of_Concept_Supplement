# Issue 6 — FedAvg vs FedProx sensitivity evaluation

## Experiment design

- Benchmarks: Breast Cancer Wisconsin (Diagnostic) and UCI Statlog (Heart), evaluated separately.
- 10 matched seeds (0–9) for every configuration.
- Dirichlet partition parameters: α = 0.1, 1, 10, 100.
- Local epochs per client per communication round: 1, 2, 5.
- FedProx coefficients: μ = 0.001, 0.01, 0.1, 1.0; FedAvg is the μ-free baseline.
- 50 synchronous rounds, SGD learning rate 0.03, no dropout, ideal availability, no update noise.
- Primary metric: global held-out test Macro-F1. Secondary metrics: test accuracy, mean client F1, worst-client F1.
- Same seed resets the data split, Dirichlet partition, and model initialisation for FedAvg and each FedProx run.
- Total: 1,200 final runs (2 datasets × 4 α values × 3 local-epoch settings × 10 seeds × [FedAvg + 4 FedProx coefficients]).

## Main findings

1. **No statistically significant FedProx advantage was detected.** Across all dataset/α/epoch/μ combinations, exact paired sign-flip tests had p ≥ 0.50 for global Macro-F1; Holm-adjusted p-values were 1.00. No paired t-test for global Macro-F1 was below 0.05 either.
2. **μ ≤ 0.1 did not change global Macro-F1 at the reported precision.** The largest tested coefficient, μ = 1.0, produced small differences in a few settings, but none was statistically significant after paired analysis and multiplicity correction.
3. The largest positive mean global Macro-F1 difference was +0.0039 for Heart, α = 1, five local epochs, μ = 1.0 (FedAvg 0.8254; FedProx 0.8293; paired bootstrap 95% CI [0.0000, 0.0096]; exact sign-flip p = 0.50; Holm-adjusted p = 1.00). This is not evidence of superiority.
4. At Heart α = 0.1 with five local epochs and μ = 1.0, FedProx was lower by 0.0018 (paired bootstrap 95% CI [−0.0055, 0.0000]). On Breast Cancer α = 0.1 and α = 10 with five epochs, μ = 1.0 was also slightly lower than FedAvg.
5. Increasing local epochs from one to five generally increased global Macro-F1 for both algorithms. This reflects more local optimisation and should not be attributed to FedProx.
6. At one local epoch, FedAvg and FedProx are mathematically expected to coincide in this implementation: the proximal penalty gradient is zero at the initial global parameters, and only one local gradient step is taken.

## Client-level metrics and partition caveat

No significant FedProx improvement was detected for mean client F1 or worst-client F1 after Holm correction. The worst-client metric is especially variable for tiny client test subsets.
The implementation forms up to ten clients and excludes partitions with fewer than four records before client train/test splitting. Consequently, retained client counts vary under strong heterogeneity: Breast Cancer α=0.1 retained 4–10 clients (mean 6.6), and Heart α=0.1 retained 3–6 (mean 5.2). At Heart α=1, 9–10 clients were retained. All algorithm comparisons are paired on the same retained clients within each seed/configuration. Cross-α comparisons therefore combine changes in label heterogeneity with changes in the number of retained clients; this limitation must be stated.

## Statistical procedure

- Paired exact sign-flip permutation test on seed-matched differences (all 2^10 sign assignments).
- Paired t-test as a secondary parametric check.
- Percentile bootstrap 95% confidence intervals for the mean paired difference (10,000 resamples per comparison in the original output).
- Holm correction applied separately within each metric across 96 comparisons.
- No p-value below 0.05 was found for the FedProx vs FedAvg comparisons.

## Interpretation for the manuscript

The results support retaining FedAvg as the primary baseline and FedProx as a comparator, not claiming FedProx superiority. The experiment does not show that FedProx is ineffective in general; it shows that, for this small MLP, full-batch local SGD, learning rate, round count, coefficient range, datasets, and synthetic partitions, the tested proximal term produced negligible or inconsistent changes.

## Files

- `issue6_raw_runs.csv`: all 1,200 seed-level final runs.
- `issue6_summary_mean_sd.csv`: grouped means and sample standard deviations.
- `issue6_paired_tests.csv`: paired differences, confidence intervals, exact sign-flip p-values, paired t-tests, and Holm adjustments.
- `issue6_main_results_table.csv`: compact manuscript-ready global Macro-F1 summary.
- `issue6_experiment_config.json`: full experiment configuration.
- `figure_issue6_breast_cancer.png` and `figure_issue6_heart_statlog.png`: sensitivity plots.

## Reproducibility note

The evaluation uses the same `local_train`, model, preprocessing, and client partition logic as `expanded_federated_experiments.py`. The final-only runner avoids repeatedly evaluating the held-out test sets during every round; checked configurations matched the packaged full-round evaluator exactly. The split routine now guards against invalid stratified splitting when a very small client test subset cannot contain all classes, while preserving the original 25% client test split.
## Issue 8 independent consistency check

The Issue 8 audit confirmed 1,200 unique raw run records, exact row-for-row agreement between the final and checkpoint CSVs, 384 paired tests with ten matched seeds each, and exact reproduction of the stored 10,000-resample bootstrap confidence intervals. Exact sign-flip p-values were independently recomputed from the raw records; the minimum was 0.50 and Holm-adjusted values were 1.00 in each metric family. See `../issue8_statistical_audit/issue6_exact_signflip_holm_recomputed.csv`.
