"""Reproduce Issue 6 FedAvg/FedProx sensitivity experiments.

The final-only evaluation path uses the same model, preprocessing, partition,
local_train and aggregation functions as expanded_federated_experiments.py.
It evaluates held-out metrics after round 50 only, avoiding repeated test-set
inspection during every training round. Checked settings match the full runner.
"""
from pathlib import Path
import itertools
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

import expanded_federated_experiments as fl

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "issue6_results"
HEART_FILE = ROOT / "heart_statlog_10seed" / "heart.dat"
SEEDS = list(range(10))
ALPHAS = [0.1, 1.0, 10.0, 100.0]
LOCAL_EPOCHS = [1, 2, 5]
MUS = [0.001, 0.01, 0.1, 1.0]
METRICS = ["test_macro_f1", "test_accuracy", "mean_client_f1", "worst_client_f1"]


def simulate_final(seed, method, alpha, epochs, mu, dataset):
    """Run 50 synchronous rounds; evaluate global/client test sets at the end."""
    fl.set_seed(seed)
    heart_file = str(HEART_FILE) if dataset == "heart_statlog" else None
    _, _, x_test, y_test, clients = fl.prepare_data(
        seed, alpha, 10, dataset, heart_file
    )
    base = fl.MLP(clients[0]["X_train"].shape[1])
    state = fl.clone_state(base.state_dict())
    param_bytes = fl.model_bytes(state)
    updates = 0
    for _ in range(50):
        states, weights = [], []
        # dropout=0 and ideal availability=1.0, so all retained clients update.
        for client in clients:
            local_state = fl.local_train(
                state,
                client["X_train"],
                client["y_train"],
                method=method,
                epochs=epochs,
                lr=0.03,
                mu=mu,
                noise=0.0,
            )
            states.append(local_state)
            weights.append(len(client["y_train"]))
            updates += 1
        if states:
            state = fl.state_average(states, weights)
    global_metrics = fl.evaluate_model(state, x_test, y_test)
    client_f1 = [
        fl.evaluate_model(state, c["X_test"], c["y_test"])["macro_f1"]
        for c in clients
    ]
    upload = param_bytes * updates // 50
    # Per-round upload and next-round download are both one model per retained client.
    communication = 2 * param_bytes * updates
    return {
        "test_accuracy": global_metrics["accuracy"],
        "test_macro_f1": global_metrics["macro_f1"],
        "mean_client_f1": float(np.mean(client_f1)),
        "worst_client_f1": float(np.min(client_f1)),
        "retained_clients": len(clients),
        "completed_rounds": 50,
        "successful_client_updates": updates,
        "total_upload_bytes": param_bytes * updates,
        "total_download_bytes": param_bytes * updates,
        "total_communication_bytes": communication,
        "total_latency_ms": 50 * fl.CONNECTIVITY["ideal"].latency_ms,
        "delayed_delivery_events_total": 0,
        "model_parameters": fl.model_num_parameters(state),
        "model_bytes_fp32": param_bytes,
    }


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, preserving original order."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((n - np.arange(n)) * p[order])
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    total = len(SEEDS) * len(ALPHAS) * len(LOCAL_EPOCHS) * 2 * (1 + len(MUS))
    done = 0
    started = time.time()
    for dataset in ["breast_cancer", "heart_statlog"]:
        for alpha in ALPHAS:
            for epochs in LOCAL_EPOCHS:
                for seed in SEEDS:
                    for method, mu in [("fedavg", 0.0)] + [("fedprox", x) for x in MUS]:
                        metrics = simulate_final(seed, method, alpha, epochs, mu, dataset)
                        rows.append({
                            "dataset": dataset,
                            "alpha": alpha,
                            "local_epochs": epochs,
                            "seed": seed,
                            "method": method,
                            "fedprox_mu": mu,
                            **metrics,
                        })
                        done += 1
                        if done % 100 == 0 or done == total:
                            pd.DataFrame(rows).to_csv(
                                OUT / "issue6_raw_runs_checkpoint.csv", index=False
                            )
                            print(f"{done}/{total} runs; elapsed {time.time()-started:.1f}s", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "issue6_raw_runs.csv", index=False)
    summary = raw.groupby(
        ["dataset", "alpha", "local_epochs", "method", "fedprox_mu"]
    )[METRICS + ["retained_clients"]].agg(["mean", "std", "min", "max"]).reset_index()
    summary.to_csv(OUT / "issue6_summary_mean_sd.csv", index=False)

    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=10)), dtype=float)
    tests = []
    for (dataset, alpha, epochs), group in raw.groupby(["dataset", "alpha", "local_epochs"]):
        avg = group[group.method == "fedavg"].set_index("seed")
        for mu in MUS:
            prox = group[(group.method == "fedprox") & (group.fedprox_mu == mu)].set_index("seed")
            seeds = sorted(set(avg.index) & set(prox.index))
            for metric in METRICS:
                x = prox.loc[seeds, metric].to_numpy(float)
                y = avg.loc[seeds, metric].to_numpy(float)
                diff = x - y
                permuted = np.abs((signs[:, :len(diff)] * diff).mean(axis=1))
                exact_p = float(np.mean(permuted >= abs(diff.mean()) - 1e-15))
                paired_t = ttest_rel(x, y)
                rng = np.random.default_rng(92000 + int(alpha * 100) + epochs + int(mu * 1000))
                boot = np.array([
                    rng.choice(diff, size=len(diff), replace=True).mean()
                    for _ in range(10000)
                ])
                tests.append({
                    "dataset": dataset, "alpha": alpha, "local_epochs": epochs,
                    "fedprox_mu": mu, "metric": metric, "n_pairs": len(diff),
                    "fedavg_mean": float(y.mean()), "fedprox_mean": float(x.mean()),
                    "difference_prox_minus_avg": float(diff.mean()),
                    "difference_sd": float(diff.std(ddof=1)),
                    "ci95_low": float(np.quantile(boot, 0.025)),
                    "ci95_high": float(np.quantile(boot, 0.975)),
                    "exact_signflip_p": exact_p,
                    "paired_t_stat": float(paired_t.statistic) if np.isfinite(paired_t.statistic) else np.nan,
                    "paired_t_p": float(paired_t.pvalue) if np.isfinite(paired_t.pvalue) else np.nan,
                })
    tests = pd.DataFrame(tests)
    for metric in METRICS:
        mask = tests.metric == metric
        tests.loc[mask, "exact_signflip_p_holm"] = holm_adjust(
            tests.loc[mask, "exact_signflip_p"].to_numpy()
        )
    tests.to_csv(OUT / "issue6_paired_tests.csv", index=False)

    config = {
        "purpose": "Issue 6 controlled FedAvg/FedProx sensitivity comparison",
        "datasets": ["Breast Cancer Wisconsin (Diagnostic)", "UCI Statlog (Heart)"],
        "seeds": SEEDS, "dirichlet_alpha": ALPHAS,
        "local_epochs": LOCAL_EPOCHS, "fedprox_mu": MUS,
        "methods": ["fedavg", "fedprox"], "rounds": 50,
        "clients_requested": 10, "learning_rate": 0.03,
        "dropout": 0.0, "connectivity": "ideal", "update_noise_std": 0.0,
        "primary_metric": "global held-out test Macro-F1",
        "secondary_metrics": METRICS[1:],
        "paired_design": "Matched dataset, alpha, local epochs and seed; same data split, client partition and initial model for FedAvg and FedProx.",
        "statistics": "Exact paired sign-flip permutation test (2^10 sign assignments), paired t-test, percentile bootstrap 95% CI (10,000 resamples), Holm adjustment within each metric across 96 comparisons.",
        "partition_note": "Up to 10 clients; partitions with fewer than 4 records are excluded by the underlying PoC partition rule. Retained client counts are recorded per run.",
        "client_split_note": "The underlying split routine preserves a 25% client test split and only stratifies when both subsets can contain all classes; otherwise it uses a deterministic unstratified split to avoid invalid small-client stratification.",
        "model": "MLP input_dim-32-2; full-batch SGD local updates",
    }
    (OUT / "issue6_experiment_config.json").write_text(json.dumps(config, indent=2))
    print(f"Completed {len(raw)} runs and {len(tests)} paired tests.")


if __name__ == "__main__":
    main()
