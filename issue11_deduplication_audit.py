"""Reproduce Issue 11 duplicate-key audit and canonical combined stress-grid file.

The original 180-row CSV is read-only input and is never modified.
A configuration/seed key is (seed, method, alpha, dropout, noise_std, connectivity).
For repeated keys, retain the first row in original file order. This avoids
selecting on runtime or model performance. All non-runtime scientific fields
must agree within each duplicate group; runtime is execution metadata and is
not used as a model-performance endpoint.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "combined_raw_runs_180.csv"
CANON = ROOT / "combined_raw_runs_deduplicated_160.csv"
OUT = ROOT / "issue11_deduplication_audit"
OUT.mkdir(exist_ok=True)
KEYS = ["seed", "method", "alpha", "dropout", "noise_std", "connectivity"]

raw = pd.read_csv(RAW)
raw.insert(0, "source_row_number", np.arange(1, len(raw) + 1))
assert len(raw) == 180
assert all(c in raw.columns for c in KEYS)

# Validate duplicate groups. Only runtime is permitted to differ.
ignore = {"source_row_number", "runtime_seconds"}
compare_cols = [c for c in raw.columns if c not in ignore and c not in KEYS]
duplicate_groups = []
duplicate_rows = []
for key, group in raw.groupby(KEYS, dropna=False, sort=False):
    if len(group) <= 1:
        continue
    first = group.iloc[0]
    differing = []
    for col in compare_cols:
        vals = group[col]
        first_val = first[col]
        equal = vals.eq(first_val) | (vals.isna() & pd.isna(first_val))
        if not bool(equal.all()):
            differing.append(col)
    if differing:
        raise ValueError(f"Duplicate key {key} differs in non-runtime fields: {differing}")
    kept_row = int(first.source_row_number)
    discarded = [int(x) for x in group.source_row_number.iloc[1:]]
    duplicate_groups.append({**dict(zip(KEYS, key)),
        "raw_rows_in_group": len(group), "retained_source_row_number": kept_row,
        "discarded_source_row_numbers": ";".join(map(str, discarded)),
        "runtime_values_seconds": ";".join(f"{x:.9f}" for x in group.runtime_seconds.dropna()) if "runtime_seconds" in group else "",
        "non_runtime_scientific_fields_identical": True})
    for _, row in group.iterrows():
        duplicate_rows.append({**{k: row[k] for k in KEYS},
            "source_row_number": int(row.source_row_number),
            "retained": int(row.source_row_number) == kept_row,
            "runtime_seconds": row.get("runtime_seconds", np.nan)})

# First occurrence in original order; no sorting by runtime, score, or outcome.
canonical = raw.drop_duplicates(KEYS, keep="first").copy()
canonical = canonical.drop(columns=["source_row_number"])
assert len(canonical) == 160
assert not canonical.duplicated(KEYS).any()
canonical.to_csv(CANON, index=False)

# Complete coverage and duplicate accounting.
counts = raw.groupby(KEYS, dropna=False).size()
assert len(counts) == 160
assert int((counts - 1).clip(lower=0).sum()) == 20
assert int((counts > 1).sum()) == 10
pd.DataFrame(duplicate_groups).to_csv(OUT / "duplicate_configuration_groups.csv", index=False)
pd.DataFrame(duplicate_rows).to_csv(OUT / "duplicate_row_disposition.csv", index=False)
counts.rename("raw_rows_for_configuration_seed").reset_index().to_csv(
    OUT / "configuration_seed_record_counts.csv", index=False)

report = {
    "original_file": RAW.name,
    "original_file_preserved_unchanged": True,
    "raw_rows": len(raw),
    "unique_configuration_seed_keys": len(counts),
    "redundant_rows_not_counted_as_independent_runs": int((counts - 1).clip(lower=0).sum()),
    "duplicate_configuration_seed_groups": int((counts > 1).sum()),
    "canonical_rows": len(canonical),
    "duplicate_key": KEYS,
    "retention_rule": "Keep the first occurrence in original CSV row order; do not select by runtime or model metric.",
    "duplicate_validation": "All non-runtime fields, including predictive metrics, communication fields, latency proxy and delay-event counts, are identical within each duplicate key group.",
    "runtime_handling": "Runtime differs across repeated executions and is treated as execution metadata; no fastest-run selection and no inferential runtime summary from these repeated records.",
    "canonical_file": CANON.name,
    "canonical_has_unique_keys": not bool(canonical.duplicated(KEYS).any()),
}
(OUT / "issue11_validation_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
