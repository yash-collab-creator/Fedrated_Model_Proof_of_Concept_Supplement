"""Issue 15: rigorous validation of the exploratory BDF aggregation candidate.

This script implements a small event-driven delayed-update queue. It is a
simulation, not a real transport/network stack. Comparator implementations
are transparent reference baselines, not exact reproductions of named papers.
"""
from __future__ import annotations
import argparse, math, sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expanded_federated_experiments as base

SCENARIOS = {
    "intermittent": {"availability": 0.60, "max_delay": 3},
    "severe": {"availability": 0.50, "max_delay": 4},
}
METHODS = ["fedavg_available", "freshness_only", "debt_only", "bdf_combined",
           "participation_history", "reliability_aware", "participation_fair_selection", "raaa_reference"]


def make_trace(seed, n_clients, rounds, scenario):
    cfg = SCENARIOS[scenario]
    rng = np.random.default_rng(seed + 98173)
    trace = []
    for _ in range(rounds):
        online = rng.random(n_clients) < cfg["availability"]
        if not online.any():
            online[int(rng.integers(0, n_clients))] = True
        delay = rng.integers(0, cfg["max_delay"] + 1, size=n_clients)
        trace.append((online, delay))
    return trace


def aggregate_delta(current, delivered, multiplier_fn):
    if not delivered:
        return base.clone_state(current), []
    masses = []
    for rec in delivered:
        mult = max(0.0, float(multiplier_fn(rec)))
        masses.append(float(rec["n"]) * mult)
    weights = np.asarray(masses, dtype=float)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        weights = np.asarray([r["n"] for r in delivered], dtype=float)
    weights /= weights.sum()
    out = base.clone_state(current)
    for key in out:
        for w, rec in zip(weights, delivered):
            out[key] += float(w) * (rec["state"][key] - rec["base"][key])
    return out, weights.tolist()


def aggregate_given_weights(current, delivered, weights):
    if not delivered:
        return base.clone_state(current), []
    out = base.clone_state(current)
    for key in out:
        for w, rec in zip(weights, delivered):
            out[key] += float(w) * (rec["state"][key] - rec["base"][key])
    return out, list(map(float, weights))


def cosine_update_alignment(local_state, base_state, previous_direction):
    if previous_direction is None:
        return 0.5
    a = torch.cat([(local_state[k] - base_state[k]).detach().reshape(-1).cpu() for k in local_state])
    b = torch.cat([previous_direction[k].detach().reshape(-1).cpu() for k in local_state])
    denom = float(torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
    if denom <= 1e-12:
        return 0.5
    cosine = float(torch.dot(a, b) / denom)
    return float(np.clip((cosine + 1.0) / 2.0, 0.0, 1.0))


def raaa_aggregate(current, delivered, reliability, now):
    if not delivered:
        return base.clone_state(current), []
    latency_values = np.asarray([float(r.get("network_latency", max(0, now - r["generated"])) ) for r in delivered], dtype=float)
    if latency_values.max() == latency_values.min():
        latency_score = np.ones(len(latency_values), dtype=float)
    else:
        latency_score = 1.0 - (latency_values - latency_values.min()) / (latency_values.max() - latency_values.min())
    raw_scores = []
    for rec, cl in zip(delivered, latency_score):
        uq = 0.7 * float(rec["local_accuracy"]) + 0.3 * float(rec["alignment_score"])
        score = 0.4 * uq + 0.4 * float(reliability[rec["client_id"]]) + 0.2 * float(cl)
        raw_scores.append(score)
    logits = np.asarray(raw_scores, dtype=float) / 0.5
    logits -= logits.max()
    weights = np.exp(logits); weights /= weights.sum()
    return aggregate_given_weights(current, delivered, weights.tolist())


def run_one(dataset, seed, scenario, alpha, rounds, n_clients, local_epochs,
            lambda_b=0.75, gamma_s=0.45, d_max=2.0, heart_data_file=None, methods=None):
    torch.set_num_threads(1)
    base.set_seed(seed)
    _, _, X_test, y_test, clients = base.prepare_data(
        seed, alpha, n_clients, dataset, heart_data_file)
    n_clients = len(clients)
    initial_model = base.MLP(clients[0]["X_train"].shape[1])
    initial = base.clone_state(initial_model.state_dict())
    trace = make_trace(seed, n_clients, rounds, scenario)
    results = []
    methods = METHODS if methods is None else methods

    for method in methods:
        state = base.clone_state(initial)
        queue = []
        debt = np.zeros(n_clients, dtype=float)
        participation = np.zeros(n_clients, dtype=float)
        reliability = np.full(n_clients, 0.5, dtype=float)
        influence = np.zeros(n_clients, dtype=float)
        successful_deliveries = np.zeros(n_clients, dtype=int)
        total_delay = 0
        delivered_count = 0
        max_staleness = 0
        previous_server_direction = None

        # Main simulated rounds. Each asynchronous client update is computed
        # from the server snapshot at generation time and delivered later.
        for t, (online, delays) in enumerate(trace):
            if method not in ("fedavg_available", "raaa_reference"):
                eligible = [cid for cid, is_online in enumerate(online) if is_online]
                if method == "participation_fair_selection" and eligible:
                    # Greedy least-participated selection proxy inspired by long-term
                    # participation-fair client-selection work. Select half of the
                    # currently online clients; this is NOT the paper's exact optimizer.
                    budget = max(1, int(math.ceil(0.5 * len(eligible))))
                    eligible = sorted(eligible, key=lambda cid: (participation[cid], cid))[:budget]
                for cid in eligible:
                    local = base.local_train(state, clients[cid]["X_train"],
                                             clients[cid]["y_train"], method="fedavg",
                                             epochs=local_epochs, lr=0.03)
                    rec = {"client_id": cid, "n": clients[cid]["train_size"],
                           "generated": t, "deliver_at": t + int(delays[cid]),
                           "base": base.clone_state(state), "state": base.clone_state(local)}
                    if method == "raaa_reference":
                        rec["local_accuracy"] = base.evaluate_model(
                            local, clients[cid]["X_train"], clients[cid]["y_train"])["accuracy"]
                        rec["alignment_score"] = cosine_update_alignment(
                            local, state, previous_server_direction)
                    queue.append(rec)
                    participation[cid] += 1
                delivered = [r for r in queue if r["deliver_at"] <= t]
                queue = [r for r in queue if r["deliver_at"] > t]
            else:
                delivered = []
                for cid, is_online in enumerate(online):
                    if is_online:
                        local = base.local_train(state, clients[cid]["X_train"],
                                                 clients[cid]["y_train"], method="fedavg",
                                                 epochs=local_epochs, lr=0.03)
                        rec = {"client_id": cid, "n": clients[cid]["train_size"],
                               "generated": t, "deliver_at": t,
                               "base": base.clone_state(state), "state": base.clone_state(local)}
                        if method == "raaa_reference":
                            rec["network_latency"] = float(delays[cid])
                            rec["local_accuracy"] = base.evaluate_model(
                                local, clients[cid]["X_train"], clients[cid]["y_train"])["accuracy"]
                            rec["alignment_score"] = cosine_update_alignment(
                                local, state, previous_server_direction)
                        delivered.append(rec)
                        participation[cid] += 1

            # Update availability reliability estimates from observed online status.
            reliability = 0.8 * reliability + 0.2 * online.astype(float)
            if method == "fedavg_available":
                if delivered:
                    denom = sum(r["n"] for r in delivered)
                    weights = [r["n"] / denom for r in delivered]
                    new_state = base.state_average([r["state"] for r in delivered],
                                                   [r["n"] for r in delivered])
                else:
                    new_state, weights = base.clone_state(state), []
            else:
                if method == "raaa_reference":
                    new_state, weights = raaa_aggregate(state, delivered, reliability, t)
                else:
                    def multiplier(rec):
                        cid = rec["client_id"]
                        age = max(0, t - rec["generated"])
                        freshness = math.exp(-gamma_s * age)
                        if method == "freshness_only": return freshness
                        if method == "debt_only": return 1.0 + lambda_b * debt[cid]
                        if method == "bdf_combined": return min(3.0, (1.0 + lambda_b * debt[cid]) * freshness)
                        if method == "participation_history":
                            return 1.0 / math.sqrt(1.0 + successful_deliveries[cid])
                        if method == "reliability_aware":
                            return max(0.05, reliability[cid]) * freshness
                        return 1.0
                    new_state, weights = aggregate_delta(state, delivered, multiplier)

            for rec, w in zip(delivered, weights):
                cid = rec["client_id"]
                influence[cid] += w
                successful_deliveries[cid] += 1
                age = max(0, t - rec["generated"])
                total_delay += age
                delivered_count += 1
                max_staleness = max(max_staleness, age)
            if method in ("debt_only", "bdf_combined"):
                debt = np.clip(debt + (1.0 / n_clients) -
                               online.astype(float) * (2.0 / n_clients), 0.0, d_max)
            previous_server_direction = {k: (new_state[k] - state[k]).detach().clone() for k in state}
            state = new_state

        # Flush delayed updates so the final evaluation does not silently discard
        # updates generated during the final configured round.
        flush_t = rounds
        while queue:
            due = [r for r in queue if r["deliver_at"] <= flush_t]
            queue = [r for r in queue if r["deliver_at"] > flush_t]
            if due:
                if method == "raaa_reference":
                    state, weights = raaa_aggregate(state, due, reliability, flush_t)
                else:
                    def flush_mult(rec):
                        cid = rec["client_id"]
                        age = max(0, flush_t - rec["generated"])
                        fresh = math.exp(-gamma_s * age)
                        if method == "freshness_only": return fresh
                        if method == "debt_only": return 1.0 + lambda_b * debt[cid]
                        if method == "bdf_combined": return min(3.0, (1.0 + lambda_b * debt[cid]) * fresh)
                        if method == "participation_history": return 1.0 / math.sqrt(1.0 + successful_deliveries[cid])
                        if method == "reliability_aware": return max(0.05, reliability[cid]) * fresh
                        return 1.0
                    state, weights = aggregate_delta(state, due, flush_mult)
                for rec, w in zip(due, weights):
                    cid = rec["client_id"]
                    influence[cid] += w
                    successful_deliveries[cid] += 1
                    age = max(0, flush_t - rec["generated"])
                    total_delay += age
                    delivered_count += 1
                    max_staleness = max(max_staleness, age)
            flush_t += 1

        global_metrics = base.evaluate_model(state, X_test, y_test)
        client_metrics = [base.evaluate_model(state, c["X_test"], c["y_test"]) for c in clients]
        counts = participation
        jain = float((counts.sum() ** 2) / (n_clients * np.square(counts).sum())) if np.square(counts).sum() else 0.0
        infl = influence / influence.sum() if influence.sum() else np.zeros_like(influence)
        influence_l1 = float(np.abs(infl - np.repeat(1.0 / n_clients, n_clients)).sum())
        results.append({"dataset": dataset, "scenario": scenario, "alpha": alpha,
                        "seed": seed, "method": method, "rounds": rounds,
                        "local_epochs": local_epochs, "clients": n_clients,
                        "lambda_b": lambda_b, "gamma_s": gamma_s, "d_max": d_max,
                        "global_macro_f1": global_metrics["macro_f1"],
                        "mean_client_macro_f1": float(np.mean([m["macro_f1"] for m in client_metrics])),
                        "worst_client_macro_f1": float(np.min([m["macro_f1"] for m in client_metrics])),
                        "participation_jain": jain,
                        "influence_l1_from_uniform": influence_l1,
                        "successful_generated_updates": int(participation.sum()),
                        "delivered_updates": int(delivered_count),
                        "mean_delivered_staleness": total_delay / delivered_count if delivered_count else 0.0,
                        "max_delivered_staleness": max_staleness,
                        "max_debt_at_end": float(debt.max()) if method in ("debt_only", "bdf_combined") else 0.0})
    return results


def summarize(raw, outdir):
    group = ["dataset", "scenario", "alpha", "method"]
    metrics = ["global_macro_f1", "mean_client_macro_f1", "worst_client_macro_f1",
               "participation_jain", "influence_l1_from_uniform", "mean_delivered_staleness"]
    rows=[]
    for keys, g in raw.groupby(group):
        row=dict(zip(group, keys)); row["n_seeds"]=g.seed.nunique()
        for m in metrics:
            row[m+"_mean"]=g[m].mean(); row[m+"_sd"]=g[m].std(ddof=1)
            sem=g[m].std(ddof=1)/math.sqrt(len(g)) if len(g)>1 else float('nan')
            row[m+"_ci95_low"]=g[m].mean()-2.262*sem if len(g)==10 else g[m].mean()-1.96*sem
            row[m+"_ci95_high"]=g[m].mean()+2.262*sem if len(g)==10 else g[m].mean()+1.96*sem
        rows.append(row)
    pd.DataFrame(rows).to_csv(outdir/"issue15_core_summary.csv", index=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["breast_cancer","heart_statlog"])
    ap.add_argument("--scenarios", nargs="+", default=["intermittent","severe"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.1,0.5,1.0,10.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--heart-data-file", default=str(HERE/"heart_statlog_10seed"/"heart.dat"))
    ap.add_argument("--output-dir", default=str(HERE/"issue15_validation_final"))
    args=ap.parse_args(); outdir=Path(args.output_dir); outdir.mkdir(parents=True,exist_ok=True)
    rows=[]; started=time.time()
    for ds in args.datasets:
      for alpha in args.alphas:
       for sc in args.scenarios:
        for seed in args.seeds:
         rows.extend(run_one(ds,seed,sc,alpha,args.rounds,args.clients,args.local_epochs,
                             heart_data_file=args.heart_data_file, methods=args.methods))
         pd.DataFrame(rows).to_csv(outdir/"issue15_core_raw_runs_partial.csv",index=False)
         print(f"completed {ds} alpha={alpha} scenario={sc} seed={seed}; rows={len(rows)} elapsed={time.time()-started:.1f}s",flush=True)
    raw=pd.DataFrame(rows)
    raw.to_csv(outdir/"issue15_core_raw_runs.csv",index=False)
    summarize(raw,outdir)
    print("CORE COMPLETE",len(raw),"rows",flush=True)

if __name__=="__main__": main()
