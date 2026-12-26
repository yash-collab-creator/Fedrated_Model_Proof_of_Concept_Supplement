# Expanded Federated Learning Experimental Supplement

This supplement extends the original proof-of-concept repository for the manuscript:

**A Privacy- and Connectivity-Aware Federated Learning Design for Rural Healthcare in India: Non-IID Data, Client Availability, and Governance Requirements**

## Issue 9 — revised client partition and evaluation protocol

The current `expanded_federated_experiments.py` implements the revised Issue 9 protocol. It first creates a stratified global 80/20 split, partitions every global training row exactly once among clients using class-wise Dirichlet sampling (resampling undersized allocations rather than dropping clients), and allocates the global held-out test rows exactly once into disjoint client test shards. Client test shards are guided by each client's training class proportions, include both classes in the supplied runs, and contain at least eight examples. Preprocessing is fitted on the global training split only. The global model is evaluated on the full global test set and each client test shard; local-only models use the corresponding client test shard. Macro-F1 uses fixed labels [0, 1]. All local-only clients start from the same initial model weights as the federated baseline.

The default client count is ten for Breast Cancer and five for the smaller Statlog Heart benchmark. The revised Issue 9 baselines use five seeds and are stored in `issue9_breast_cancer_5seed/` and `issue9_heart_statlog_5seed/`. Run `python issue9_partition_evaluation_audit.py` to regenerate the partition manifest, coverage checks, confidence intervals, and paired tests in `issue9_partition_audit/`.

**Important:** The older Issue 5 stress grid, Issue 6 sensitivity sweep, and Issue 8 ten-seed baselines were generated under the previous partition protocol. They remain in the package for audit history only. They have not been rerun under Issue 9 and must not be pooled with the revised baseline results. See `../ISSUE_9_DATA_PARTITION_AND_CLIENT_EVALUATION_AUDIT.md`.

## What was added

- Independent benchmark support for the original Breast Cancer Wisconsin dataset and the UCI Statlog (Heart) dataset
- Dataset-specific input dimensions and independent preprocessing/splits; datasets are never merged

- Centralized baseline
- Local-only baseline
- FedAvg baseline
- FedProx baseline
- Framework-compatible operational profile
- Dirichlet alpha: 100, 10, 1, 0.1
- Client dropout: 0%, 10%, 20%, 30%, 40%
- Synthetic connectivity scenarios: ideal, moderate, poor, intermittent, severe
- Latency, availability and stale-update stress simulation
- Model communication-byte accounting
- Five seeds by default; ten in `--profile full`
- Mean +/- standard deviation summaries
- Convergence CSVs
- Publication-oriented PNG plots

## Important interpretation rule

`framework_profile` is **not a new FL algorithm**. It uses FedProx as the optimization mechanism and evaluates it under the operational resilience settings represented by the framework. Do not describe it as a newly invented optimizer.

Connectivity values are synthetic stress scenarios, not measurements of rural Indian PHC networks. The latency proxy is calculated per round as base_latency_ms × (1 + synthetic delayed-delivery event count), summed over rounds. Configured bandwidth is not used to calculate this proxy. Communication bytes count model-parameter payload only and exclude protocol/network overhead; they are not measured transfer volumes.

The Gaussian update-noise experiment is a utility stress test only. It does not provide differential privacy and does not calculate epsilon or delta.

## Second benchmark: UCI Statlog (Heart)

The script now supports `--dataset heart_statlog`. UCI describes this benchmark as 270 instances, 13 predictors, a binary absence/presence target, and no missing values. The categorical/binary predictors are one-hot encoded; the remaining numeric predictors are standardized using the training split only. The original UCI target labels (1=absence, 2=presence) are mapped to 0/1.

The dataset can be loaded automatically through `ucimlrepo` (internet access required), or from the official `heart.dat` file downloaded from the [UCI Statlog (Heart) dataset page](https://archive.ics.uci.edu/dataset/145/statlog%2Bheart). If using a local file, pass `--heart-data-file heart.dat`.

### Legacy 10-seed replication (pre-Issue 9 partition protocol)

Run this after installing requirements and obtaining `heart.dat`:

```bash
python expanded_federated_experiments.py --dataset heart_statlog --heart-data-file heart.dat --seeds 0 1 2 3 4 5 6 7 8 9 --methods centralized local_only fedavg fedprox --alphas 100 0.1 --dropouts 0 --connectivity ideal --noises 0 --rounds 50 --local-epochs 2 --lr 0.03 --clients 10 --outdir heart_statlog_10seed
```

This creates an independent second-dataset result directory. Do not combine its rows with the Breast Cancer runs when calculating confidence intervals or statistical tests. Analyse each dataset separately, and describe cross-dataset differences as descriptive replication evidence rather than pooled patient-level evidence.

The official UCI `heart.dat` file supplied by the author is included under `heart_statlog_10seed/heart.dat`. The previous Heart baseline results are retained in `heart_statlog_10seed/` for audit history only. They use the pre-Issue 9 partition protocol and are superseded by the revised five-seed runs in `issue9_heart_statlog_5seed/`.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Smoke test

```bash
python expanded_federated_experiments.py --profile smoke --outdir smoke_results
```

## Publication-oriented experiment

The default `paper` profile uses 5 seeds, 50 rounds, all four alpha values, the five dropout levels, and the five connectivity scenarios. To avoid an unnecessarily huge Cartesian product, connectivity scenarios are evaluated at zero dropout while dropout robustness is evaluated separately under the ideal network.

```bash
python expanded_federated_experiments.py --profile paper --outdir expanded_results
```

## Full stress sweep

```bash
python expanded_federated_experiments.py --profile full --outdir full_results
```

The full profile uses 10 seeds and all configured stress dimensions and can take substantially longer.

## Outputs

- `raw_runs.csv`: one final result row per seed/condition
- `summary_mean_sd.csv`: mean and sample SD across seeds
- `convergence_raw.csv`: per-round seed-level results
- `convergence_mean_sd.csv`: per-round mean/SD
- `publication_final_round_results.csv`: compact table for manuscript processing
- `experiment_config.json`: exact configuration used
- `figure_convergence_alpha_0_1.png`: convergence plot
- `figure_worst_client_vs_alpha.png`: worst-client heterogeneity plot

## Scientific reporting

The paper should report these as controlled simulation results. They should not be presented as clinical validation, real rural connectivity measurements, legal compliance, or evidence of differential privacy unless separate experiments establish those claims.

## Important clarification: no asynchronous FL implementation

The supplied `expanded_federated_experiments.py` uses synchronous, round-based aggregation. Client dropout and scenario availability determine which clients participate in each round. The field previously named `stale_updates` has been renamed `delayed_delivery_events` because it counts random synthetic delay flags only. A flagged update is still aggregated in the same round; it is not queued for later delivery, does not retain a stale model version, and is not processed using a staleness-aware aggregation rule. Therefore, these experiments do **not** implement asynchronous federated learning. They evaluate synthetic client availability/partial participation and a modelled delay penalty only.

To implement genuine asynchronous FL in future work, add an event-driven server, update queue, client model-version identifiers, arrival-time processing, explicit staleness calculation, and a pre-specified stale-update aggregation rule. Then rerun all relevant experiments and report those results separately.

## Important clarification: no hierarchical aggregation implementation
The supplied experiment uses a flat topology: simulated clients send their model updates directly to one central server, which performs the aggregation. There are no district/CHC/regional aggregators, no region-specific model states, and no second-stage aggregation of regional models. The three-tier architecture in the manuscript is conceptual only. No experimental result in this supplement demonstrates the accuracy, communication savings, resilience, or security of hierarchical aggregation. A future implementation must add at least two aggregation levels and compare them with the flat baseline under matched data partitions, client participation, and communication assumptions.


## Important clarification: no secure aggregation or consent-governance implementation
The executable experiment uses ordinary flat server-side aggregation of client updates. It does not implement cryptographic masking, key exchange, secure summation, a secure-aggregation protocol, or a cryptographic threat model. The results therefore provide no secure-aggregation guarantee and no security evaluation.

The experiment also has no consent registry or governance workflow. It does not issue notices, record or verify consent, bind participation to an authorised purpose, enforce purpose restrictions, process withdrawal, apply retention/deletion rules, or generate an audit trail. Consent traceability, purpose-match rate, withdrawal-handling success, audit completeness, and provenance latency are proposed future evaluation criteria only; no values for these metrics are produced. ABDM/DPDP references in the manuscript are contextual design requirements, not evidence of technical integration or legal compliance.

A future secure-aggregation implementation must document its protocol and threat model, including key management, collusion assumptions, client-dropout behaviour, and communication/computation overhead, and should receive independent security review. A future consent workflow must define institutional roles, notices, purpose binding, consent-state provenance, withdrawal handling, retention/deletion procedures, and auditable events, followed by institutional/legal review and empirical validation.

Dataset citation: UCI Machine Learning Repository, *Statlog (Heart)*, DOI: [10.24432/C57303](https://doi.org/10.24432/C57303), CC BY 4.0. See `DATASET_DIVERSITY_STATUS.md` for the precise implementation and execution boundary.


## Issue 6: FedAvg/FedProx sensitivity sweep

The manuscript includes a matched 1,200-run sensitivity evaluation across both datasets, four Dirichlet alpha values (0.1, 1, 10, 100), three local-epoch settings (1, 2, 5), ten seeds, and four FedProx coefficients (0.001, 0.01, 0.1, 1.0), with FedAvg as the matched baseline. The comparison isolates the optimiser by holding dropout at zero, connectivity ideal, update noise zero, rounds at 50, and learning rate at 0.03.

Run the sweep from this directory:

```bash
python issue6_fedavg_fedprox_sweep.py
```

The script uses the packaged `expanded_federated_experiments.py` functions and local `heart_statlog_10seed/heart.dat`. It writes seed-level runs, mean/SD summaries, exact paired sign-flip permutation tests, paired t-tests, bootstrap confidence intervals, Holm-adjusted p-values, and a configuration record under `issue6_results/`. The checked run generated 1,200 records. The final-only evaluation was cross-checked against the full per-round evaluator for representative configurations.

**Result:** no statistically significant FedProx advantage was detected. Coefficients up to 0.1 did not change global Macro-F1 at the reported precision; the largest tested coefficient (1.0) produced only small, inconsistent changes. Retain FedAvg as the primary baseline and FedProx as a comparator; do not claim FedProx superiority.

**Legacy partition limitation:** the historical Issue 5/6 runs were generated by an earlier implementation that could exclude undersized client partitions. This limitation applies to those archived records only. The current Issue 9 implementation resamples undersized allocations, retains all clients, and uses disjoint client test shards; see the Issue 9 audit at the top of this README.

## Issue 8 statistical validation audit

The `issue8_statistical_audit.py` script audits the packaged seed-level records and recomputes confidence intervals, paired tests, bootstrap intervals, and Holm adjustments. Run it from this directory with `python issue8_statistical_audit.py`. It does not generate new model runs. See `../ISSUE_8_STATISTICAL_VALIDATION_AUDIT.md` for findings and limitations. Use `combined_raw_runs_deduplicated_160.csv` as the canonical five-seed combined stress-grid file. The original `combined_raw_runs_180.csv` is preserved unchanged for audit history; it contains 20 redundant rows across 10 repeated configuration/seed keys. The canonical file uses the first occurrence in original row order, never the fastest runtime or best metric. See `ISSUE_11_EXPERIMENTAL_ARCHIVE_DEDUPLICATION_AUDIT.md`.
