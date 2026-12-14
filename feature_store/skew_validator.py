"""Skew-parity validator comparing offline Parquet features against online store values."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from feature_store.config import FeatureStoreConfig, load_config
from feature_store.offline_store import ParquetOfflineStore
from feature_store.online_store import OnlineFeatureStore, create_online_store


NUMERIC_FEATURES = ("imputed_amount", "rolling_feature_value")
EXACT_FEATURES = ("category_hash_bucket", "category")


@dataclass
class FeatureSkewMetric:
    feature_name: str
    compared_count: int
    mismatched_count: int
    max_abs_diff: float = 0.0
    mean_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    passed: bool = True

    @property
    def parity_rate(self) -> float:
        if self.compared_count == 0:
            return 1.0
        return (self.compared_count - self.mismatched_count) / self.compared_count


@dataclass
class SkewReport:
    total_offline_rows: int
    matched_online_rows: int
    missing_online_rows: int
    abs_tolerance: float
    rel_tolerance: float
    metrics: Dict[str, FeatureSkewMetric] = field(default_factory=dict)
    sample_mismatches: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def is_skew_free(self) -> bool:
        if self.missing_online_rows > 0:
            return False
        return all(m.passed for m in self.metrics.values())


class SkewValidator:
    """Validates parity between offline Parquet rows and online store records."""

    def __init__(
        self,
        config: Optional[FeatureStoreConfig] = None,
        offline_store: Optional[ParquetOfflineStore] = None,
        online_store: Optional[OnlineFeatureStore] = None,
    ) -> None:
        self.config = config or load_config()
        self.offline_store = offline_store or ParquetOfflineStore(self.config)
        self.online_store = online_store or create_online_store(self.config)
        self.abs_tol = self.config.skew_validation.abs_tolerance
        self.rel_tol = self.config.skew_validation.rel_tolerance

    def validate(self, batch_name: Optional[str] = None) -> SkewReport:
        offline_rows = self.offline_store.read_features(batch_name=batch_name)
        keys: List[Tuple[str, int]] = [
            (str(r["entity_id"]), int(r["event_timestamp"])) for r in offline_rows
        ]
        online_map = self.online_store.batch_lookup(keys)

        matched_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        missing_count = 0

        for off_row in offline_rows:
            key = (str(off_row["entity_id"]), int(off_row["event_timestamp"]))
            onl_row = online_map.get(key)
            if onl_row is None:
                missing_count += 1
            else:
                matched_pairs.append((off_row, onl_row))

        metrics: Dict[str, FeatureSkewMetric] = {}
        sample_mismatches: List[Dict[str, Any]] = []

        for feat in NUMERIC_FEATURES:
            abs_diffs: List[float] = []
            rel_diffs: List[float] = []
            mismatches = 0

            for off_r, onl_r in matched_pairs:
                v_off = float(off_r[feat])
                v_onl = float(onl_r[feat])
                abs_d = abs(v_off - v_onl)
                denom = max(abs(v_off), abs(v_onl), 1e-12)
                rel_d = abs_d / denom

                abs_diffs.append(abs_d)
                rel_diffs.append(rel_d)

                within_tol = (abs_d <= self.abs_tol) or (rel_d <= self.rel_tol)
                if not (math.isfinite(abs_d) and within_tol):
                    mismatches += 1
                    if len(sample_mismatches) < 10:
                        sample_mismatches.append(
                            {
                                "entity_id": off_r["entity_id"],
                                "event_timestamp": off_r["event_timestamp"],
                                "feature": feat,
                                "offline": v_off,
                                "online": v_onl,
                                "abs_diff": abs_d,
                            }
                        )

            metrics[feat] = FeatureSkewMetric(
                feature_name=feat,
                compared_count=len(matched_pairs),
                mismatched_count=mismatches,
                max_abs_diff=max(abs_diffs) if abs_diffs else 0.0,
                mean_abs_diff=(sum(abs_diffs) / len(abs_diffs)) if abs_diffs else 0.0,
                max_rel_diff=max(rel_diffs) if rel_diffs else 0.0,
                passed=(mismatches == 0),
            )

        for feat in EXACT_FEATURES:
            mismatches = 0
            for off_r, onl_r in matched_pairs:
                if off_r[feat] != onl_r[feat]:
                    mismatches += 1
                    if len(sample_mismatches) < 10:
                        sample_mismatches.append(
                            {
                                "entity_id": off_r["entity_id"],
                                "event_timestamp": off_r["event_timestamp"],
                                "feature": feat,
                                "offline": off_r[feat],
                                "online": onl_r[feat],
                            }
                        )

            metrics[feat] = FeatureSkewMetric(
                feature_name=feat,
                compared_count=len(matched_pairs),
                mismatched_count=mismatches,
                max_abs_diff=float(mismatches),
                mean_abs_diff=float(mismatches) / len(matched_pairs) if matched_pairs else 0.0,
                max_rel_diff=1.0 if mismatches > 0 else 0.0,
                passed=(mismatches == 0),
            )

        return SkewReport(
            total_offline_rows=len(offline_rows),
            matched_online_rows=len(matched_pairs),
            missing_online_rows=missing_count,
            abs_tolerance=self.abs_tol,
            rel_tolerance=self.rel_tol,
            metrics=metrics,
            sample_mismatches=sample_mismatches,
        )