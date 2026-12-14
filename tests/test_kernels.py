"""Unit tests for Rust PyO3 transformation kernels."""

import math
import pytest

from feature_store.rust_bridge import hash_categorical, impute_missing, rolling_aggregation


def test_impute_missing_mean_and_median():
    vals = [10.0, None, 20.0, math.nan, 30.0]
    imputed_mean = impute_missing(vals, strategy="mean")
    assert imputed_mean == pytest.approx([10.0, 20.0, 20.0, 20.0, 30.0])

    imputed_median = impute_missing(vals, strategy="median")
    assert imputed_median == pytest.approx([10.0, 20.0, 20.0, 20.0, 30.0])


def test_impute_missing_grouped_and_forward_fill():
    vals = [10.0, None, 100.0, None]
    groups = ["a", "a", "b", "b"]
    # Group 'a' mean = 10.0, group 'b' mean = 100.0
    grouped = impute_missing(vals, strategy="mean", group_keys=groups)
    assert grouped == pytest.approx([10.0, 10.0, 100.0, 100.0])

    # Forward fill per group: first element of group 'b' has no prior in 'b', uses fallback
    ffill = impute_missing([None, 5.0, None, 8.0], strategy="forward_fill", fill_value=-1.0, group_keys=["x", "x", "y", "y"])
    assert ffill == pytest.approx([-1.0, 5.0, -1.0, 8.0])


def test_rolling_aggregation_window_and_entities():
    timestamps = [100, 120, 200, 105, 130]
    values = [10.0, 5.0, 50.0, 3.0, 7.0]
    entities = ["e1", "e1", "e1", "e2", "e2"]

    # Window of 30s:
    # e1 at t=100 -> [10.0] = 10.0
    # e1 at t=120 -> [10.0, 5.0] = 15.0
    # e1 at t=200 -> [50.0] = 50.0 (120 is 80s ago > 30s)
    # e2 at t=105 -> [3.0] = 3.0
    # e2 at t=130 -> [7.0] = 7.0 (105 is 25s ago <= 30s -> 10.0)
    res = rolling_aggregation(timestamps, values, window_seconds=30, agg="sum", entity_ids=entities)
    assert res == pytest.approx([10.0, 15.0, 50.0, 3.0, 10.0])


def test_hash_categorical_deterministic_and_bounded():
    cats = ["payments", "checkout", "search", "payments"]
    buckets = hash_categorical(cats, num_buckets=64, seed=42)
    assert len(buckets) == 4
    assert buckets[0] == buckets[3]
    assert all(0 <= b < 64 for b in buckets)