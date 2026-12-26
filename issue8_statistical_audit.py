#!/usr/bin/env python3
"""Issue 8: reproducible consistency audit for seed-level statistical evidence.
Run from this directory: python issue8_statistical_audit.py
This script audits packaged records; it does not generate new FL experiments.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "issue8_statistical_audit"
OUT.mkdir(exist_ok=True)
report = {"scope": "audit/re-analysis of existing packaged records; no new model runs", "checks": {}}

# ---------- Issue 5 focused Breast Cancer baseline ----------
bc = pd.read_csv(ROOT / "issue5_10seed_baseline" / "raw_runs.csv")
expected_methods = {"centralized", "local_only", "fedavg", "fedprox"}
assert len(bc) == 40
assert set(bc.method) == expected_methods
assert set(bc.seed.astype(int)) == set(range(10))
assert not bc.duplicated(["seed", "method"]).any()
assert all(len(g) == 10 and set(g.seed.astype(int)) == set(range(10)) for _, g in bc.groupby("method"))


def t_ci(x):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    lo, hi = stats.t.interval(0.95, n - 1, loc=mean, scale=stats.sem(x))
    return {"n": n, "mean": mean, "sd": sd, "ci95_low": float(lo), "ci95_high": float(hi)}

ci_rows = []
for method, metric in [
    ("centralized", "test_macro_f1"), ("fedavg", "test_macro_f1"),
    ("fedprox", "test_macro_f1"), ("fedavg", "mean_client_f1"),
    ("fedprox", "mean_client_f1"), ("local_only", "mean_client_f1")]:
    ci_rows.append({"dataset": "breast_cancer", "alpha": 0.1, "method": method, "metric": metric,
                    **t_ci(bc.loc[bc.method.eq(method), metric])})
pd.DataFrame(ci_rows).to_csv(OUT / "recomputed_confidence_intervals.csv", index=False)

# Paired Breast Cancer exploratory tests, seed-matched.
wide = bc.pivot(index="seed", columns="method")
rows = []
for label, metric, a, b in [
    ("FedAvg minus FedProx", "test_macro_f1", "fedavg", "fedprox"),
    ("FedAvg minus centralized", "test_macro_f1", "fedavg", "centralized"),
    ("FedAvg minus local-only", "mean_client_f1", "fedavg", "local_only")]:
    diff = (wide[(metric, a)] - wide[(metric, b)]).to_numpy(float)
    if np.allclose(diff, 0):
        pt = pw = np.nan
        note = "All paired differences are zero; test is not informative."
    else:
        pt = float(stats.ttest_rel(wide[(metric, a)], wide[(metric, b)]).pvalue)
        pw = float(stats.wilcoxon(wide[(metric, a)], wide[(metric, b)], method="exact").pvalue)
        note = "Exploratory seed-paired comparison; one dataset/configuration."
    rows.append({"comparison": label, "metric": metric, "n_pairs": len(diff),
                 "mean_difference": float(diff.mean()), "difference_sd": float(diff.std(ddof=1)),
                 "paired_t_p": pt, "wilcoxon_exact_p": pw, "note": note})
bc_tests = pd.DataFrame(rows)
# Holm correction within each endpoint family. In this focused comparison there
# is one non-degenerate paired contrast per endpoint; FedAvg/FedProx are identical.
for pcol, acol in [("paired_t_p", "paired_t_p_holm"), ("wilcoxon_exact_p", "wilcoxon_exact_p_holm")]:
    bc_tests[acol] = np.nan
    for metric, idx in bc_tests.groupby("metric").groups.items():
        mask = bc_tests.loc[idx, pcol].notna()
        valid_idx = list(bc_tests.loc[idx].index[mask])
        if valid_idx:
            bc_tests.loc[valid_idx, acol] = multipletests(bc_tests.loc[valid_idx, pcol], method="holm")[1]
bc_tests.to_csv(OUT / "breast_cancer_paired_tests_holm.csv", index=False)

# Reproduce the packaged 50,000-resample paired bootstrap interval.
a_bc = wide[("mean_client_f1", "fedavg")].astype(float).to_numpy()
b_bc = wide[("mean_client_f1", "local_only")].astype(float).to_numpy()
diff_bc = a_bc - b_bc
rng_bc = np.random.default_rng(20261125)
boot_bc = rng_bc.choice(diff_bc, size=(50000, len(diff_bc)), replace=True).mean(axis=1)
bc_boot = {"n_pairs": 10, "replicates": 50000, "seed": 20261125,
            "mean_difference": float(diff_bc.mean()),
            "ci95_low": float(np.quantile(boot_bc, 0.025)),
            "ci95_high": float(np.quantile(boot_bc, 0.975))}
(OUT / "breast_cancer_paired_bootstrap_ci_recomputed.json").write_text(json.dumps(bc_boot, indent=2))

# ---------- Heart benchmark: validate 80 seed-level records and adjust paired tests ----------
heart = pd.read_csv(ROOT / "heart_statlog_10seed" / "heart_statlog_raw_runs_80.csv")
assert len(heart) == 80
assert not heart.duplicated(["seed", "method", "alpha"]).any()
assert set(heart.seed.astype(int)) == set(range(10))
assert set(heart.alpha.unique()) == {0.1, 100.0}
assert all(len(g) == 10 and set(g.seed.astype(int)) == set(range(10))
           for _, g in heart.groupby(["alpha", "method"]))
heart_ci = []
for (alpha, method), g in heart.groupby(["alpha", "method"]):
    metric = "mean_client_f1" if method == "local_only" else "test_macro_f1"
    heart_ci.append({"dataset": "heart_statlog", "alpha": alpha, "method": method,
                     "metric": metric, **t_ci(g[metric])})
pd.DataFrame(heart_ci).to_csv(OUT / "heart_recomputed_confidence_intervals.csv", index=False)

heart_tests = pd.read_csv(ROOT / "heart_statlog_10seed" / "heart_statlog_paired_tests.csv")
# Recompute p-values and paired differences directly from raw records.
recalc = []
for alpha in [0.1, 100.0]:
    a = heart[(heart.alpha == alpha) & (heart.method == "fedavg")].set_index("seed")
    for method, metric, label in [
        ("centralized", "test_macro_f1", "FedAvg minus centralized test Macro-F1"),
        ("local_only", "mean_client_f1", "FedAvg minus local-only mean client F1"),
        ("fedprox", "test_macro_f1", "FedAvg minus FedProx test Macro-F1")]:
        b = heart[(heart.alpha == alpha) & (heart.method == method)].set_index("seed")
        diff = a.loc[sorted(a.index), metric].to_numpy(float) - b.loc[sorted(a.index), metric].to_numpy(float)
        if np.allclose(diff, 0):
            pt = pw = np.nan
            note = "Identical paired values; inferential test not applicable."
        else:
            pt = float(stats.ttest_rel(a.loc[sorted(a.index), metric], b.loc[sorted(b.index), metric]).pvalue)
            pw = float(stats.wilcoxon(a.loc[sorted(a.index), metric], b.loc[sorted(b.index), metric], method="auto").pvalue)
            note = "Seed-paired; SciPy auto method (exact for this n); exploratory; Holm-adjusted within this metric family across two alpha values."
        rng_h = np.random.default_rng(20261125 + int(alpha * 10))
        boot_h = rng_h.choice(diff, size=(50000, len(diff)), replace=True).mean(axis=1)
        recalc.append({"alpha": alpha, "comparison": label, "metric": metric, "n_pairs": len(diff),
                       "mean_paired_difference": float(diff.mean()), "paired_t_p": pt,
                       "wilcoxon_p": pw, "difference_sd": float(diff.std(ddof=1)),
                       "bootstrap_ci95_low_recomputed": float(np.quantile(boot_h, 0.025)),
                       "bootstrap_ci95_high_recomputed": float(np.quantile(boot_h, 0.975)), "note": note})
ht = pd.DataFrame(recalc)
for metric in ["test_macro_f1", "mean_client_f1"]:
    for pcol, acol in [("paired_t_p", "paired_t_p_holm"), ("wilcoxon_p", "wilcoxon_p_holm")]:
        mask = ht.metric.eq(metric) & ht[pcol].notna()
        ht[acol] = ht.get(acol, pd.Series(np.nan, index=ht.index))
        if mask.sum(): ht.loc[mask, acol] = multipletests(ht.loc[mask, pcol], method="holm")[1]
ht.to_csv(OUT / "heart_paired_tests_holm_recomputed.csv", index=False)

# ---------- Issue 6: validate 1,200 matched rows, paired tests and multiplicity ----------
i6 = pd.read_csv(ROOT / "issue6_results" / "issue6_raw_runs.csv")
i6_checkpoint = pd.read_csv(ROOT / "issue6_results" / "issue6_raw_runs_checkpoint.csv")
key = ["dataset", "alpha", "local_epochs", "seed", "method", "fedprox_mu"]
assert len(i6) == 1200 and not i6.duplicated(key).any()
assert len(i6_checkpoint) == len(i6)
assert i6.sort_values(key).reset_index(drop=True).equals(i6_checkpoint.sort_values(key).reset_index(drop=True))
assert set(i6.seed.astype(int)) == set(range(10))
assert all(len(g) == 5 and set(g.method) == {"fedavg", "fedprox"}
           for _, g in i6.groupby(["dataset", "alpha", "local_epochs", "seed"]))
i6t = pd.read_csv(ROOT / "issue6_results" / "issue6_paired_tests.csv")
assert len(i6t) == 384 and not i6t.duplicated(["dataset", "alpha", "local_epochs", "fedprox_mu", "metric"]).any()
assert (i6t.n_pairs == 10).all()
# Recompute exact sign-flip p-values (2^10 assignments) from raw paired records.
signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * 10)).T.reshape(-1, 10)
recalc_i6 = []
for (dataset, alpha, epochs), grp in i6.groupby(["dataset", "alpha", "local_epochs"]):
    avg = grp[grp.method.eq("fedavg")].set_index("seed")
    for mu in [0.001, 0.01, 0.1, 1.0]:
        prox = grp[(grp.method.eq("fedprox")) & (grp.fedprox_mu == mu)].set_index("seed")
        for metric in ["test_macro_f1", "test_accuracy", "mean_client_f1", "worst_client_f1"]:
            diff = prox.loc[range(10), metric].to_numpy(float) - avg.loc[range(10), metric].to_numpy(float)
            if np.allclose(diff, 0): p = 1.0
            else:
                perm = np.abs((signs * diff).mean(axis=1))
                p = float(np.mean(perm >= abs(diff.mean()) - 1e-15))
            rng_i6 = np.random.default_rng(92000 + int(alpha * 100) + epochs + int(mu * 1000))
            boot_i6 = rng_i6.choice(diff, size=(10000, len(diff)), replace=True).mean(axis=1)
            recalc_i6.append({"dataset": dataset, "alpha": alpha, "local_epochs": epochs,
                              "fedprox_mu": mu, "metric": metric, "exact_signflip_p_recomputed": p,
                              "mean_difference_prox_minus_avg": float(diff.mean()),
                              "bootstrap_ci95_low_recomputed": float(np.quantile(boot_i6, 0.025)),
                              "bootstrap_ci95_high_recomputed": float(np.quantile(boot_i6, 0.975)),
                              "all_differences_zero": bool(np.allclose(diff, 0))})
i6audit = pd.DataFrame(recalc_i6)
join_keys = ["dataset", "alpha", "local_epochs", "fedprox_mu", "metric"]
joined_i6 = i6audit.merge(i6t, on=join_keys, suffixes=("_recomputed", "_stored"), validate="one_to_one")
assert np.allclose(joined_i6.bootstrap_ci95_low_recomputed, joined_i6.ci95_low, atol=1e-12)
assert np.allclose(joined_i6.bootstrap_ci95_high_recomputed, joined_i6.ci95_high, atol=1e-12)
for metric, idx in i6audit.groupby("metric").groups.items():
    i6audit.loc[idx, "holm_adjusted_exact_signflip_p"] = multipletests(
        i6audit.loc[idx, "exact_signflip_p_recomputed"], method="holm")[1]
i6audit.to_csv(OUT / "issue6_exact_signflip_holm_recomputed.csv", index=False)

# ---------- Combined five-seed stress grid / duplicate-file reconciliation ----------
combo = pd.read_csv(ROOT / "combined_raw_runs_deduplicated_160.csv")
combo180 = pd.read_csv(ROOT / "combined_raw_runs_180.csv")
assert len(combo) == 160 and not combo.duplicated().any()
assert len(combo180) == 180
# Stress table scenarios are represented by five FedProx seed records each.
conn_rows = []
for scenario in ["ideal", "moderate", "poor", "intermittent", "severe"]:
    g = combo[(combo.connectivity == scenario) & (combo.alpha == 0.1) &
              (combo.dropout == 0) & (combo.noise_std == 0) & (combo.method == "fedprox")]
    assert len(g) == 5 and set(g.seed.astype(int)) == set(range(5))
    conn_rows.append({"scenario": scenario, "n_seeds": len(g),
                      "macro_f1_mean": g.test_macro_f1.mean(), "macro_f1_sd": g.test_macro_f1.std(ddof=1),
                      "worst_client_f1_mean": g.worst_client_f1.mean(),
                      "worst_client_f1_sd": g.worst_client_f1.std(ddof=1),
                      "communication_MB_mean": g.total_communication_bytes.mean()/1e6,
                      "communication_MB_sd": g.total_communication_bytes.std(ddof=1)/1e6,
                      "latency_proxy_seconds_mean": g.total_latency_ms.mean()/1000,
                      "latency_proxy_seconds_sd": g.total_latency_ms.std(ddof=1)/1000,
                      "synthetic_delay_flags_mean": g.delayed_delivery_events_total.mean()})
conn = pd.DataFrame(conn_rows)
conn.to_csv(OUT / "connectivity_seed_level_recomputed_summary.csv", index=False)
# Validate table summary values to tolerances.
stored_conn = pd.read_csv(ROOT / "corrected_table_connectivity.csv")
for _, row in conn.iterrows():
    old = stored_conn[stored_conn.scenario.eq(row.scenario)].iloc[0]
    for newc, oldc in [("macro_f1_mean", "macro_f1_mean"), ("macro_f1_sd", "macro_f1_sd"),
                       ("communication_MB_mean", "communication_MB_mean"),
                       ("communication_MB_sd", "communication_MB_sd"),
                       ("latency_proxy_seconds_mean", "modelled_latency_proxy_seconds_mean"),
                       ("latency_proxy_seconds_sd", "modelled_latency_proxy_seconds_sd")]:
        assert np.isclose(row[newc], old[oldc], atol=1e-9), (row.scenario, newc, row[newc], old[oldc])

# The 180-row aggregate contains duplicated configurations; the 160-row file is canonical.
# Compare the canonical key/metric rows as a multiset after dropping duplicated records.
identity = ["seed", "method", "alpha", "dropout", "noise_std", "connectivity"]
canonical_counts = combo180.groupby(identity, dropna=False).size()
expected_first = combo180.drop_duplicates(identity, keep="first").reset_index(drop=True)
actual_canonical = combo.reset_index(drop=True)
assert len(canonical_counts) == 160
assert int((canonical_counts - 1).clip(lower=0).sum()) == 20
assert int((canonical_counts > 1).sum()) == 10
assert list(expected_first.columns) == list(actual_canonical.columns)
pd.testing.assert_frame_equal(expected_first, actual_canonical, check_dtype=False, check_exact=True)

# Issue 6 multiplicity summary and connectivity limitations.
report["checks"].update({
    "breast_cancer_10seed": {"rows": len(bc), "unique_seed_method_pairs": int(bc[["seed", "method"]].drop_duplicates().shape[0]),
                             "complete_seed_panel": True, "duplicate_seed_method_rows": int(bc.duplicated(["seed", "method"]).sum()),
                             "ci_recomputed": True},
    "heart_statlog_10seed": {"rows": len(heart), "unique_seed_method_alpha_cells": int(heart[["seed", "method", "alpha"]].drop_duplicates().shape[0]),
                             "complete_seed_panel_per_alpha_method": True, "duplicate_rows": int(heart.duplicated(["seed", "method", "alpha"]).sum()),
                             "holm_adjustment": "recomputed separately within global Macro-F1 and mean-client-F1 families across the two alpha values"},
    "issue6_fedavg_fedprox": {"raw_rows": len(i6), "checkpoint_matches_final": True,
                              "paired_tests": len(i6t), "all_tests_have_10_pairs": True,
                              "tests_per_metric": 96,
                              "minimum_exact_signflip_p": float(i6audit.exact_signflip_p_recomputed.min()),
                              "maximum_holm_adjusted_p": float(i6audit.holm_adjusted_exact_signflip_p.max()),
                              "all_holm_adjusted_p_at_least_0_05": bool((i6audit.holm_adjusted_exact_signflip_p >= 0.05).all()),
                              "zero_difference_test_count": int(i6audit.all_differences_zero.sum())},
    "five_seed_stress_grid": {"canonical_rows": len(combo), "original_archive_rows": len(combo180),
                              "unique_configuration_seed_keys": len(canonical_counts),
                              "redundant_repeated_rows": int((canonical_counts - 1).clip(lower=0).sum()),
                              "repeated_configuration_seed_groups": int((canonical_counts > 1).sum()),
                              "canonical_first_occurrence_rule_verified": True,
                              "connectivity_scenarios_recomputed": len(conn),
                              "connectivity_seed_records_per_scenario": 5,
                              "connectivity_summary_matches_seed_records": True,
                              "connectivity_method": "FedProx records; FedAvg not separately recorded for non-ideal scenarios in the canonical combined file"}
})
report["limitations"] = [
    "The five-seed stress grid is exploratory and is not upgraded to ten-seed evidence by the focused baseline or Issue 6 sweep.",
    "Connectivity scenario summaries are reproducible from five seed-level FedProx records per scenario; the combined file contains no separate FedAvg records for non-ideal scenarios.",
    "The 180-row combined file contains 20 redundant rows across 10 repeated configuration/seed keys. The original file is preserved unchanged; use combined_raw_runs_deduplicated_160.csv as the canonical analysis file, generated by the documented first-occurrence rule.",
    "The Breast Cancer paired tests are exploratory; Holm-adjusted values are supplied for the two non-degenerate comparisons, but this does not create external validity.",
    "All datasets are small public benchmarks with synthetic client partitions; no clinical or rural-India inference is justified."
]
(OUT / "issue8_validation_report.json").write_text(json.dumps(report, indent=2))

# Machine-readable manifest identifying authoritative records.
manifest = pd.DataFrame([
    ["Breast Cancer focused baseline", "issue5_10seed_baseline/raw_runs.csv", 40, "10 seeds x 4 methods; canonical"],
    ["Heart focused baseline", "heart_statlog_10seed/heart_statlog_raw_runs_80.csv", 80, "10 seeds x 4 methods x 2 alpha values; canonical"],
    ["FedAvg/FedProx sweep", "issue6_results/issue6_raw_runs.csv", 1200, "Matches checkpoint exactly; canonical"],
    ["Five-seed combined stress grid", "combined_raw_runs_deduplicated_160.csv", 160, "Canonical combined file; includes five seed-level records per connectivity scenario"],
    ["Superseded combined file", "combined_raw_runs_180.csv", 180, "Original preserved; 20 redundant rows across 10 repeated keys; audit history only"]
], columns=["experiment", "authoritative_file", "rows", "audit_status"])
manifest.to_csv(OUT / "seed_level_record_manifest.csv", index=False)
print(json.dumps(report, indent=2))
print("Wrote Issue 8 audit outputs to", OUT)
