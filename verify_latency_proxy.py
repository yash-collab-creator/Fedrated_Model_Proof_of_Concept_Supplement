"""Verify the published synthetic latency-proxy summary against the documented formula.

This validates arithmetic/labels only; it does not simulate or measure a real network.
"""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
config = json.loads((HERE / "experiment_config.json").read_text())
assert config.get("bandwidth_used_to_calculate_latency") is False
summary = pd.read_csv(HERE / "corrected_table_connectivity.csv")
expected = {
    "ideal": 1.00,
    "moderate": 6.62,
    "poor": 23.34,
    "intermittent": 80.00,
    "severe": 179.10,
}
for _, row in summary.iterrows():
    name = row["scenario"]
    value = float(row["modelled_latency_proxy_seconds_mean"])
    assert abs(value - expected[name]) < 0.011, (name, value, expected[name])
    assert int(row["n_seeds"]) == 5
print("Verified: five scenario means match the documented modelled latency-proxy summary.")
print("Boundary: configured bandwidth is not used; these are not measured transfer times.")
