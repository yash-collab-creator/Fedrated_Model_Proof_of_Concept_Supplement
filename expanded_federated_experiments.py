"""
Expanded experimental supplement for:
"A Privacy and Connectivity-Aware Federated Learning Framework for Rural Healthcare in India:
 Integrating Non-IID optimisation, Tiered Aggregation, and Consent-Aware Governance"

This script evaluates public healthcare benchmarks independently:
- Breast Cancer Wisconsin (Diagnostic), sklearn (original benchmark)
- UCI Statlog (Heart), 270 rows and 13 predictors (second benchmark)
- separate stratified 80/20 splits and preprocessing per dataset
- synthetic class-wise Dirichlet client partitions
- input-dimension-32-2 MLP
- SGD, lr=0.03

New evaluation:
1. Centralized baseline
2. Local-only baseline
3. FedAvg
4. FedProx
5. Framework-compatible operational profile (FedProx + resilience settings)
6. alpha = 100, 10, 1, 0.1
7. dropout = 0, 10, 20, 30, 40%
8. synthetic connectivity: bandwidth, latency, availability, delayed/stale updates
9. communication byte accounting
10. configurable 5 or 10 seeds
11. mean +/- SD summary CSVs
12. convergence CSV and PNG plots

IMPORTANT SCIENTIFIC SCOPE:
- The "framework_profile" is NOT claimed to be a new optimization algorithm.
  It is an operational evaluation profile combining established FedProx optimization
  with simulated resilience conditions. It must not be described as a novel FL method.
- Connectivity values are synthetic stress scenarios, not measured rural Indian network traces.
- update_noise_std is a utility stress test, NOT differential privacy. No epsilon/delta guarantee.
- Aggregation is ordinary flat server-side aggregation; no cryptographic secure aggregation,
  key management, secure-sum protocol, or security guarantee is implemented.
- No consent registry, notice, purpose enforcement, withdrawal handling, retention/deletion
  workflow, or audit log is implemented. Governance metrics are not measured.
- The script does not establish legal compliance, clinical validation, or real PHC deployment.
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


torch.set_num_threads(1)
DEVICE = "cpu"

METHODS = ["centralized", "local_only", "fedavg", "fedprox", "framework_profile"]
ALPHAS = [100.0, 10.0, 1.0, 0.1]
DROPOUTS = [0.0, 0.1, 0.2, 0.3, 0.4]
NOISES = [0.0, 0.001, 0.005, 0.01, 0.02]


@dataclass(frozen=True)
class ConnectivityScenario:
    name: str
    bandwidth_kbps: float
    latency_ms: float
    availability: float
    stale_probability: float


CONNECTIVITY = {
    "ideal": ConnectivityScenario("ideal", 10000, 20, 1.00, 0.00),
    "moderate": ConnectivityScenario("moderate", 2000, 100, 0.90, 0.05),
    "poor": ConnectivityScenario("poor", 512, 300, 0.80, 0.10),
    "intermittent": ConnectivityScenario("intermittent", 128, 800, 0.60, 0.25),
    "severe": ConnectivityScenario("severe", 64, 1500, 0.50, 0.40),
}


class MLP(torch.nn.Module):
    """Two-layer MLP: 30-32-2, retained from the original PoC."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clone_state(state):
    return {k: v.detach().clone() for k, v in state.items()}


def state_average(states, weights):
    if not states:
        raise RuntimeError("No client state available for aggregation.")
    total = float(np.sum(weights))
    out = {}
    for key in states[0]:
        out[key] = sum(
            states[i][key].float() * float(weights[i])
            for i in range(len(states))
        ) / total
    return out


def model_num_parameters(state):
    return int(sum(v.numel() for v in state.values()))


def model_bytes(state, dtype_bytes=4):
    return model_num_parameters(state) * dtype_bytes


def local_train(
    global_state,
    X,
    y,
    method="fedavg",
    epochs=2,
    lr=0.03,
    mu=0.01,
    noise=0.0,
    clip=1.0,
):
    """Local SGD/FedProx training.

    FedProx objective:
        local_loss + (mu/2) * ||w - w_global||^2
    """
    model = MLP(X.shape[1])
    model.load_state_dict(global_state)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    y_tensor = torch.tensor(y, dtype=torch.long, device=DEVICE)
    criterion = torch.nn.CrossEntropyLoss()

    reference = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
    }

    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_tensor)
        loss = criterion(logits, y_tensor)
        if method in {"fedprox", "framework_profile"} and mu > 0:
            prox = 0.0
            for name, param in model.named_parameters():
                prox = prox + torch.sum((param - reference[name]) ** 2)
            loss = loss + 0.5 * mu * prox
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

    local_state = model.state_dict()
    protected = {}
    for key, value in local_state.items():
        delta = value - global_state[key]
        if noise > 0:
            delta = delta + torch.randn_like(delta) * noise
        protected[key] = global_state[key] + delta
    return protected


def evaluate_model(state, X, y):
    model = MLP(X.shape[1])
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
    }


def dirichlet_partition_indices(y, n_clients, alpha, seed, min_size=1, max_attempts=10000):
    """Partition every index exactly once using class-wise Dirichlet allocation.

    Re-sample allocations that create empty/undersized clients rather than silently
    dropping those clients and their records.
    """
    y = np.asarray(y, dtype=int)
    classes = np.unique(y)
    for attempt in range(max_attempts):
        rng = np.random.default_rng(seed + attempt * 104729)
        allocations = [[] for _ in range(n_clients)]
        for cls in classes:
            indices = np.where(y == cls)[0].copy()
            rng.shuffle(indices)
            proportions = rng.dirichlet(np.repeat(alpha, n_clients))
            # Multinomial allocation gives integer counts that sum exactly to class size.
            counts = rng.multinomial(len(indices), proportions)
            cursor = 0
            for cid, count in enumerate(counts):
                allocations[cid].extend(indices[cursor:cursor + count].tolist())
                cursor += count
        sizes = [len(a) for a in allocations]
        if min(sizes) >= min_size:
            for a in allocations:
                rng.shuffle(a)
            flat = [i for a in allocations for i in a]
            if len(flat) != len(y) or len(set(flat)) != len(y):
                raise AssertionError("Dirichlet partition lost or duplicated records")
            return allocations, attempt + 1
    raise RuntimeError(
        f"Could not form {n_clients} clients with at least {min_size} records "
        f"after {max_attempts} attempts (n={len(y)}, alpha={alpha})."
    )


def make_clients(X_train, y_train, X_test, y_test, n_clients=10, alpha=0.1, seed=0):
    """Create disjoint client train/test shards from separate global partitions.

    All global training records are assigned to exactly one client. The global held-out
    test set is independently allocated to clients using the training clients' class
    proportions, so no client test record is used for fitting or preprocessing.
    """
    train_allocations, attempts = dirichlet_partition_indices(
        y_train, n_clients, alpha, seed, min_size=2
    )
    class_to_client_counts = {}
    for cls in np.unique(y_train):
        class_to_client_counts[int(cls)] = np.array([
            np.sum(np.asarray(y_train)[a] == cls) for a in train_allocations
        ], dtype=float)

    # Allocate each held-out class across clients in proportion to its training
    # distribution, using largest-remainder apportionment so every test row is used once.
    test_allocations = [[] for _ in range(n_clients)]
    rng = np.random.default_rng(seed + 900001)
    for cls in np.unique(y_test):
        cls_indices = np.where(np.asarray(y_test) == cls)[0]
        rng.shuffle(cls_indices)
        weights = class_to_client_counts[int(cls)]
        if weights.sum() == 0:
            weights = np.ones(n_clients, dtype=float)
        # Give every client at least one example of each class when the held-out
        # class has enough observations, then apportion the remainder by train mix.
        if len(cls_indices) >= n_clients:
            remaining = len(cls_indices) - n_clients
            exact = remaining * weights / weights.sum()
            counts = 1 + np.floor(exact).astype(int)
            remainder = len(cls_indices) - int(counts.sum())
            if remainder:
                order = np.argsort(-(exact - np.floor(exact)))
                counts[order[:remainder]] += 1
        else:
            exact = len(cls_indices) * weights / weights.sum()
            counts = np.floor(exact).astype(int)
            remainder = len(cls_indices) - int(counts.sum())
            if remainder:
                order = np.argsort(-(exact - counts))
                counts[order[:remainder]] += 1
        cursor = 0
        for cid, count in enumerate(counts):
            test_allocations[cid].extend(cls_indices[cursor:cursor + count].tolist())
            cursor += count

    # Balance very small held-out shards without duplicating or dropping records.
    # Preserve at least one example of each class in every donor where possible.
    min_test_size = min(8, max(1, len(y_test) // n_clients))
    for cid in range(n_clients):
        while len(test_allocations[cid]) < min_test_size:
            donors = [j for j in range(n_clients)
                      if len(test_allocations[j]) > min_test_size]
            if not donors:
                break
            donor = max(donors, key=lambda j: len(test_allocations[j]))
            receiver_classes = {int(y_test[i]) for i in test_allocations[cid]}
            donor_counts = {cls: sum(int(y_test[i]) == cls for i in test_allocations[donor])
                            for cls in np.unique(y_test)}
            transferable = [cls for cls, count in donor_counts.items() if count > 1]
            if not transferable:
                raise RuntimeError("Cannot balance client test shards without losing class support")
            preferred = [cls for cls in transferable if int(cls) not in receiver_classes]
            chosen_cls = preferred[0] if preferred else max(transferable, key=lambda c: donor_counts[c])
            move_pos = next(pos for pos, idx in enumerate(test_allocations[donor])
                            if int(y_test[idx]) == int(chosen_cls))
            test_allocations[cid].append(test_allocations[donor].pop(move_pos))

    flat_test = [idx for shard in test_allocations for idx in shard]
    if len(flat_test) != len(y_test) or len(set(flat_test)) != len(y_test) or sorted(flat_test) != list(range(len(y_test))):
        raise AssertionError("Client test partition lost or duplicated held-out records")

    clients = []
    for cid, (train_idx, test_idx) in enumerate(zip(train_allocations, test_allocations)):
        clients.append({
            "X_train": X_train[train_idx],
            "y_train": y_train[train_idx],
            "X_test": X_test[test_idx],
            "y_test": y_test[test_idx],
            "client_id": cid,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "train_class_0": int(np.sum(y_train[train_idx] == 0)),
            "train_class_1": int(np.sum(y_train[train_idx] == 1)),
            "test_class_0": int(np.sum(y_test[test_idx] == 0)),
            "test_class_1": int(np.sum(y_test[test_idx] == 1)),
            "partition_attempts": attempts,
        })
    return clients


def load_benchmark_dataset(dataset_name, heart_data_file=None):
    """Load an independently evaluated public benchmark.

    heart_statlog is fetched from the UCI repository at run time using ucimlrepo.
    It is not merged with the Breast Cancer dataset.
    """
    if dataset_name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int)
    if dataset_name == "heart_statlog":
        if heart_data_file:
            heart_frame = pd.read_csv(heart_data_file, sep=r"\s+", header=None)
            if heart_frame.shape[1] != 14:
                raise ValueError(
                    f"Expected 14 columns in UCI heart.dat (13 predictors + target), got {heart_frame.shape[1]}"
                )
            features = heart_frame.iloc[:, :13].copy()
            features.columns = [
                "age", "sex", "chest_pain", "resting_bp", "cholesterol",
                "fasting_blood_sugar", "ecg", "max_heart_rate", "exercise_angina",
                "oldpeak", "slope", "major_vessels", "thal"
            ]
            target = heart_frame.iloc[:, 13]
        else:
            try:
                from ucimlrepo import fetch_ucirepo
            except ImportError as exc:
                raise RuntimeError(
                    "Provide --heart-data-file heart.dat or install ucimlrepo with: pip install ucimlrepo"
                ) from exc
            dataset = fetch_ucirepo(id=145)
            features = dataset.data.features.copy()
            target = dataset.data.targets.iloc[:, 0]
        # Preserve categorical semantics for encoded nominal/binary variables.
        # Continuous predictors: age, resting BP, cholesterol, max HR, oldpeak.
        categorical_positions = [1, 2, 5, 6, 8, 10, 11, 12]
        categorical_columns = [features.columns[i] for i in categorical_positions]
        features = pd.get_dummies(
            features, columns=categorical_columns, dtype=float
        )
        X = features.to_numpy(dtype=np.float32)
        # UCI labels are 1=absence and 2=presence; map to 0/1.
        y_values = pd.to_numeric(target, errors="raise").to_numpy(dtype=int)
        y = (y_values == 2).astype(int)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("Unexpected target encoding in UCI Statlog Heart dataset")
        return X, y
    raise ValueError(f"Unknown dataset: {dataset_name}")


def prepare_data(seed, alpha, n_clients=10, dataset_name="breast_cancer", heart_data_file=None):
    X, y = load_benchmark_dataset(dataset_name, heart_data_file)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    # Fit preprocessing on the global training partition only. The independent global
    # test partition is transformed but never used to estimate preprocessing parameters.
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    clients = make_clients(
        X_train, y_train, X_test, y_test, n_clients, alpha, seed
    )
    return X_train, y_train, X_test, y_test, clients


def run_centralized(seed, rounds=50, local_epochs=2, lr=0.03, dataset_name="breast_cancer", heart_data_file=None):
    set_seed(seed)
    X, y = load_benchmark_dataset(dataset_name, heart_data_file)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    model = MLP(X_train.shape[1])
    state = clone_state(model.state_dict())
    history = []
    # Each global round performs the same number of local epochs for comparability.
    for r in range(1, rounds + 1):
        state = local_train(state, X_train, y_train, "fedavg", local_epochs, lr)
        m = evaluate_model(state, X_test, y_test)
        history.append({"round": r, **m})
    final = history[-1]
    return final, history


def run_local_only(seed, alpha, n_clients=10, local_epochs=2, lr=0.03, dataset_name="breast_cancer", heart_data_file=None):
    set_seed(seed)
    _, _, X_test, y_test, clients = prepare_data(seed, alpha, n_clients, dataset_name, heart_data_file)
    client_rows = []
    # Give every isolated client the same initial parameters as the global/federated
    # baselines, so differences reflect local versus aggregated training rather than
    # different random initialisations.
    base_model = MLP(clients[0]["X_train"].shape[1])
    initial_state = clone_state(base_model.state_dict())
    for cid, c in enumerate(clients):
        state = local_train(initial_state, c["X_train"], c["y_train"], "fedavg", local_epochs, lr)
        m = evaluate_model(state, c["X_test"], c["y_test"])
        client_rows.append(m)
    mean_f1 = float(np.mean([r["macro_f1"] for r in client_rows]))
    worst_f1 = float(np.min([r["macro_f1"] for r in client_rows]))
    global_m = {"accuracy": np.nan, "macro_f1": np.nan}
    return {
        "test_accuracy": global_m["accuracy"],
        "test_macro_f1": global_m["macro_f1"],
        "mean_client_f1": mean_f1,
        "worst_client_f1": worst_f1,
        "retained_clients": len(clients),
        "total_client_train_records": int(sum(c["train_size"] for c in clients)),
        "total_client_test_records": int(sum(c["test_size"] for c in clients)),
        "min_client_train_records": int(min(c["train_size"] for c in clients)),
        "min_client_test_records": int(min(c["test_size"] for c in clients)),
    }, []


def simulate_federated(
    seed,
    method,
    alpha,
    dropout=0.0,
    noise=0.0,
    connectivity="ideal",
    rounds=50,
    local_epochs=2,
    lr=0.03,
    fedprox_mu=0.01,
    n_clients=10,
    dataset_name="breast_cancer",
    heart_data_file=None,
):
    set_seed(seed)
    _, _, X_test, y_test, clients = prepare_data(seed, alpha, n_clients, dataset_name, heart_data_file)
    base = MLP(clients[0]["X_train"].shape[1])
    state = clone_state(base.state_dict())
    rng = np.random.default_rng(seed + 10000)
    net = CONNECTIVITY[connectivity]
    param_bytes = model_bytes(state)
    history = []
    total_upload = 0
    total_download = 0
    total_modelled_latency_proxy_ms = 0.0
    delayed_delivery_events = 0
    successful_client_updates = 0
    completed_rounds = 0

    for r in range(1, rounds + 1):
        states, weights = [], []
        round_upload = 0
        selected = 0
        round_delay_events = 0
        for cid, c in enumerate(clients):
            if rng.random() < dropout:
                continue
            if rng.random() > net.availability:
                continue
            selected += 1
            update = local_train(
                state,
                c["X_train"], c["y_train"],
                method=method,
                epochs=local_epochs,
                lr=lr,
                mu=fedprox_mu,
                noise=noise,
            )
            # Connectivity stress is modeled as a delivery property, not as real measured latency.
            if rng.random() < net.stale_probability:
                round_delay_events += 1
                # Synthetic delay flag only: the update is still aggregated in this same synchronous round.
                # This is not a queued update, stale model version, or asynchronous FL event.
            states.append(update)
            weights.append(len(c["y_train"]))
            round_upload += param_bytes
            successful_client_updates += 1

        if states:
            state = state_average(states, weights)
            completed_rounds += 1
        # Server-to-client broadcast for the next round.
        round_download = param_bytes * selected
        round_latency_proxy = net.latency_ms * (1 + round_delay_events)
        total_upload += round_upload
        total_download += round_download
        total_modelled_latency_proxy_ms += round_latency_proxy
        delayed_delivery_events += round_delay_events

        global_m = evaluate_model(state, X_test, y_test)
        client_f1 = [
            evaluate_model(state, c["X_test"], c["y_test"])["macro_f1"]
            for c in clients
        ]
        history.append({
            "round": r,
            "test_accuracy": global_m["accuracy"],
            "test_macro_f1": global_m["macro_f1"],
            "mean_client_f1": float(np.mean(client_f1)),
            "worst_client_f1": float(np.min(client_f1)),
            "participating_clients": selected,
            "delayed_delivery_events": round_delay_events,
            "upload_bytes": round_upload,
            "download_bytes": round_download,
            "modelled_latency_proxy_ms": round_latency_proxy,
        })

    final = history[-1]
    final.update({
        "test_accuracy": final["test_accuracy"],
        "test_macro_f1": final["test_macro_f1"],
        "mean_client_f1": final["mean_client_f1"],
        "worst_client_f1": final["worst_client_f1"],
        "retained_clients": len(clients),
        "completed_rounds": completed_rounds,
        "successful_client_updates": successful_client_updates,
        "total_upload_bytes": total_upload,
        "total_download_bytes": total_download,
        "total_communication_bytes": total_upload + total_download,
        "total_modelled_latency_proxy_ms": total_modelled_latency_proxy_ms,
        # Compatibility alias for older analysis scripts; interpret only as a proxy.
        "total_latency_ms": total_modelled_latency_proxy_ms,
        "delayed_delivery_events_total": delayed_delivery_events,
        "model_parameters": model_num_parameters(state),
        "model_bytes_fp32": param_bytes,
        "total_client_train_records": int(sum(c["train_size"] for c in clients)),
        "total_client_test_records": int(sum(c["test_size"] for c in clients)),
        "min_client_train_records": int(min(c["train_size"] for c in clients)),
        "min_client_test_records": int(min(c["test_size"] for c in clients)),
    })
    return final, history


def run_one(seed, method, alpha, dropout, noise, connectivity, args):
    started = time.perf_counter()
    if method == "centralized":
        final, history = run_centralized(seed, args.rounds, args.local_epochs, args.lr, args.dataset, args.heart_data_file)
        row = {
            "seed": seed, "method": method, "alpha": alpha,
            "dropout": 0.0, "noise_std": noise, "connectivity": "ideal",
            "test_accuracy": final["accuracy"], "test_macro_f1": final["macro_f1"],
            "mean_client_f1": np.nan, "worst_client_f1": np.nan,
            "retained_clients": np.nan, "completed_rounds": args.rounds,
            "successful_client_updates": np.nan, "total_upload_bytes": np.nan,
            "total_download_bytes": np.nan, "total_communication_bytes": np.nan,
            "total_modelled_latency_proxy_ms": np.nan, "total_latency_ms": np.nan, "delayed_delivery_events_total": 0,
        }
    elif method == "local_only":
        final, history = run_local_only(seed, alpha, args.clients, args.local_epochs, args.lr, args.dataset, args.heart_data_file)
        row = {
            "seed": seed, "method": method, "alpha": alpha,
            "dropout": 0.0, "noise_std": noise, "connectivity": "ideal",
            **final, "completed_rounds": 1, "successful_client_updates": np.nan,
            "total_upload_bytes": np.nan, "total_download_bytes": np.nan,
            "total_communication_bytes": np.nan, "total_modelled_latency_proxy_ms": np.nan, "total_latency_ms": np.nan,
            "delayed_delivery_events_total": 0,
        }
    else:
        effective_method = "fedprox" if method == "framework_profile" else method
        final, history = simulate_federated(
            seed, effective_method, alpha, dropout, noise, connectivity,
            args.rounds, args.local_epochs, args.lr, args.fedprox_mu, args.clients, args.dataset, args.heart_data_file
        )
        row = {
            "seed": seed, "method": method, "alpha": alpha,
            "dropout": dropout, "noise_std": noise, "connectivity": connectivity,
            **final,
        }
    row["dataset"] = args.dataset
    row["runtime_seconds"] = time.perf_counter() - started
    return row, history


def save_summary(raw, outdir):
    metric_cols = [
        "test_accuracy", "test_macro_f1", "mean_client_f1", "worst_client_f1",
        "total_communication_bytes", "total_modelled_latency_proxy_ms", "delayed_delivery_events_total",
    ]
    keys = ["dataset", "method", "alpha", "dropout", "noise_std", "connectivity"]
    grouped = raw.groupby(keys, dropna=False)
    rows = []
    for key, g in grouped:
        row = dict(zip(keys, key))
        row["n_seeds"] = len(g)
        for metric in metric_cols:
            vals = pd.to_numeric(g[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "summary_mean_sd.csv", index=False)
    return summary


def save_convergence(history_rows, outdir):
    if not history_rows:
        return None
    hist = pd.DataFrame(history_rows)
    hist.to_csv(outdir / "convergence_raw.csv", index=False)
    keys = ["dataset", "method", "alpha", "dropout", "noise_std", "connectivity", "round"]
    metrics = ["test_macro_f1", "worst_client_f1", "mean_client_f1"]
    rows = []
    for key, g in hist.groupby(keys, dropna=False):
        row = dict(zip(keys, key))
        row["n_seeds"] = g["seed"].nunique()
        for metric in metrics:
            vals = pd.to_numeric(g[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        rows.append(row)
    conv = pd.DataFrame(rows)
    conv.to_csv(outdir / "convergence_mean_sd.csv", index=False)
    return conv


def make_plots(conv, outdir):
    if conv is None or conv.empty:
        return
    # Plot 1: convergence for main methods at strong non-IID, no dropout, ideal network.
    subset = conv[(conv.alpha == 0.1) & (conv.dropout == 0.0) &
                  (conv.connectivity == "ideal") & (conv.noise_std == 0.0)]
    if not subset.empty:
        plt.figure(figsize=(8, 5))
        for method in ["fedavg", "fedprox", "framework_profile"]:
            d = subset[subset.method == method]
            if not d.empty:
                plt.plot(d["round"], d["test_macro_f1_mean"], label=method)
        plt.xlabel("Global round")
        plt.ylabel("Global Macro-F1")
        plt.title("Convergence under strong non-IID partition (alpha=0.1)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "figure_convergence_alpha_0_1.png", dpi=300)
        plt.close()

    # Plot 2: worst-client F1 vs alpha for FedAvg/FedProx.
    subset = conv[(conv.dropout == 0.0) & (conv.connectivity == "ideal") &
                  (conv.noise_std == 0.0) & (conv["round"] == conv["round"].max())]
    if not subset.empty:
        plt.figure(figsize=(8, 5))
        for method in ["fedavg", "fedprox", "framework_profile"]:
            d = subset[subset.method == method].sort_values("alpha", ascending=False)
            if not d.empty:
                plt.plot(d["alpha"], d["worst_client_f1_mean"], marker="o", label=method)
        plt.xscale("log")
        plt.xlabel("Dirichlet alpha (log scale)")
        plt.ylabel("Worst-client Macro-F1")
        plt.title("Worst-client performance across statistical heterogeneity")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "figure_worst_client_vs_alpha.png", dpi=300)
        plt.close()


def parse_args():
    p = argparse.ArgumentParser(description="Expanded FL experimental supplement")
    p.add_argument("--profile", choices=["smoke", "full", "paper"], default="paper")
    p.add_argument("--dataset", choices=["breast_cancer", "heart_statlog"], default="breast_cancer",
                   help="Run each benchmark independently.")
    p.add_argument("--heart-data-file", type=str, default=None,
                   help="Optional local UCI heart.dat file (14 whitespace-separated columns).")
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=None)
    p.add_argument("--alphas", nargs="+", type=float, default=None)
    p.add_argument("--dropouts", nargs="+", type=float, default=None)
    p.add_argument("--connectivity", nargs="+", choices=list(CONNECTIVITY), default=None)
    p.add_argument("--noises", nargs="+", type=float, default=None)
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--fedprox-mu", type=float, default=0.01)
    p.add_argument("--clients", type=int, default=None)
    p.add_argument("--outdir", type=str, default="expanded_results")
    return p.parse_args()


def apply_profile(args):
    if args.clients is None:
        # Smaller Heart benchmark: fewer clients reduce unstable tiny test shards.
        args.clients = 5 if args.dataset == "heart_statlog" else 10
    if args.profile == "smoke":
        args.seeds = args.seeds or [0]
        args.methods = args.methods or ["fedavg", "fedprox", "framework_profile"]
        args.alphas = args.alphas or [0.1, 100.0]
        args.dropouts = args.dropouts or [0.0, 0.2]
        args.connectivity = args.connectivity or ["ideal", "poor"]
        args.noises = args.noises or [0.0]
        args.rounds = args.rounds or 3
    elif args.profile == "full":
        args.seeds = args.seeds or list(range(10))
        args.methods = args.methods or METHODS
        args.alphas = args.alphas or ALPHAS
        args.dropouts = args.dropouts or DROPOUTS
        args.connectivity = args.connectivity or list(CONNECTIVITY)
        args.noises = args.noises or NOISES
        args.rounds = args.rounds or 50
    else:  # paper
        # Balanced publication-oriented default. The full Cartesian product is intentionally
        # avoided because it would create a large, redundant compute burden.
        args.seeds = args.seeds or list(range(5))
        args.methods = args.methods or METHODS
        args.alphas = args.alphas or ALPHAS
        args.dropouts = args.dropouts or DROPOUTS
        args.connectivity = args.connectivity or ["ideal", "moderate", "poor", "intermittent", "severe"]
        args.noises = args.noises or [0.0]
        args.rounds = args.rounds or 50
    return args


def main():
    args = apply_profile(parse_args())
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    # Avoid an unnecessarily huge Cartesian product. Connectivity is only varied for
    # federated methods; dropout is held at zero for connectivity experiments by default.
    rows = []
    history_rows = []

    for method in args.methods:
        for alpha in args.alphas:
            dropout_values = args.dropouts if method not in {"centralized", "local_only"} else [0.0]
            connectivity_values = args.connectivity if method not in {"centralized", "local_only"} else ["ideal"]
            # For the paper profile, connectivity is evaluated separately at zero dropout;
            # dropout robustness remains an independent experiment.
            for dropout in dropout_values:
                for connectivity in connectivity_values:
                    if connectivity != "ideal" and dropout != 0.0:
                        continue
                    for noise in args.noises:
                        for seed in args.seeds:
                            row, history = run_one(
                                seed, method, alpha, dropout, noise, connectivity, args
                            )
                            rows.append(row)
                            for h in history:
                                history_rows.append({
                                    "seed": seed,
                                    "dataset": args.dataset,
                                    "method": method,
                                    "alpha": alpha,
                                    "dropout": dropout,
                                    "noise_std": noise,
                                    "connectivity": connectivity,
                                    **h,
                                })
                            print(
                                f"done method={method} alpha={alpha} dropout={dropout} "
                                f"connectivity={connectivity} seed={seed}"
                            )

    raw = pd.DataFrame(rows)
    raw.to_csv(outdir / "raw_runs.csv", index=False)
    summary = save_summary(raw, outdir)
    conv = save_convergence(history_rows, outdir)
    make_plots(conv, outdir)

    config = {
        "profile": args.profile,
        "seeds": args.seeds,
        "methods": args.methods,
        "alphas": args.alphas,
        "dropouts": args.dropouts,
        "connectivity": {k: asdict(v) for k, v in CONNECTIVITY.items()},
        "noise_std": args.noises,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "learning_rate": args.lr,
        "fedprox_mu": args.fedprox_mu,
        "clients": args.clients,
        "dataset": args.dataset,
        "heart_data_file": args.heart_data_file,
        "dataset_source": ("UCI Statlog (Heart), repository id 145, 270 rows, 13 source predictors; local heart.dat or ucimlrepo fetch" if args.dataset == "heart_statlog" else "Breast Cancer Wisconsin (Diagnostic), sklearn"),
        "model": "MLP input-dimension-32-2 (input dimension determined independently per dataset)",
        "heart_statlog_preprocessing": "one-hot encode nominal/binary predictors; standardize using global training split only; target 1=absence/2=presence mapped to 0/1",
        "partition_protocol": "Stratified global 80/20 split first. Every global training record is allocated exactly once to a client using class-wise Dirichlet partitioning; undersized allocations are resampled rather than dropped. The held-out global test set is allocated disjointly to client test shards in proportion to each client's training class distribution. Global and per-client evaluations use the same untouched held-out test records.",
        "client_evaluation": "Global model is evaluated on the complete global test set and on each disjoint client test shard; mean/worst client Macro-F1 use fixed labels [0,1] and zero_division=0. Local-only models use their own client training shard and corresponding held-out client test shard.",
        "client_count_policy": "Default 10 clients for Breast Cancer and 5 clients for the smaller Statlog Heart benchmark; override with --clients if justified and report client test support.",
        "privacy_note": "Gaussian update noise is utility stress testing only; no epsilon/delta DP guarantee.",
        "connectivity_note": "Synthetic synchronous stress test only. Cumulative modelled latency proxy = sum over rounds of base_latency_ms * (1 + synthetic_delay_event_count_in_round). Configured bandwidth is not used in this formula. Communication bytes count model-parameter payload only, excluding protocol/network overhead. No measured network traces or transfer-time estimates are produced.",
        "framework_note": "framework_profile = FedProx operational profile with resilience stress settings; not a novel optimizer.",
    }
    with open(outdir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Publication-friendly final-round table.
    final_cols = [
        "method", "alpha", "dropout", "noise_std", "connectivity", "seed",
        "test_accuracy", "test_macro_f1", "mean_client_f1", "worst_client_f1",
        "total_communication_bytes", "total_modelled_latency_proxy_ms", "delayed_delivery_events_total",
    ]
    raw[[c for c in final_cols if c in raw.columns]].to_csv(
        outdir / "publication_final_round_results.csv", index=False
    )

    print("\nGenerated expanded experiment artefacts in:", outdir)
    print("  raw_runs.csv")
    print("  summary_mean_sd.csv")
    print("  convergence_raw.csv")
    print("  convergence_mean_sd.csv")
    print("  publication_final_round_results.csv")
    print("  experiment_config.json")
    print("  figure_convergence_alpha_0_1.png (when applicable)")
    print("  figure_worst_client_vs_alpha.png (when applicable)")
    print(f"\nTotal final-run rows: {len(raw)}")


if __name__ == "__main__":
    main()
