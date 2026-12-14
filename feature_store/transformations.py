"""Deterministic feature transformations shared across batch ETL and online inference."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from feature_store.config import FeatureStoreConfig, load_config
from feature_store.rust_bridge import hash_categorical, impute_missing, rolling_aggregation


class FeatureTransformer:
    """Executes identical deterministic Rust transformation logic for batch and live inputs."""

    def __init__(self, config: Optional[FeatureStoreConfig] = None) -> None:
        self.config = config or load_config()

    def transform_records(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Transforms a list of raw event dictionaries into feature-ready rows."""
        if not records:
            return []

        t_cfg = self.config.transformations
        entity_col = self.config.entity_key
        ts_col = self.config.timestamp_key

        entity_ids: List[str] = [str(r[entity_col]) for r in records]
        timestamps: List[int] = [int(r[ts_col]) for r in records]
        raw_amounts: List[Optional[float]] = [
            r.get("amount", r.get("value", None)) for r in records
        ]
        categories: List[str] = [str(r.get("category", "unknown")) for r in records]

        imputed_values = impute_missing(
            raw_amounts,
            strategy=t_cfg.imputation_strategy,
            fill_value=t_cfg.imputation_constant,
            group_keys=entity_ids,
        )

        rolling_vals = rolling_aggregation(
            timestamps=timestamps,
            values=imputed_values,
            window_seconds=t_cfg.rolling_window_seconds,
            agg=t_cfg.rolling_agg,
            entity_ids=entity_ids,
        )

        category_buckets = hash_categorical(
            categories=categories,
            num_buckets=t_cfg.hash_num_buckets,
            seed=t_cfg.hash_seed,
        )

        enriched: List[Dict[str, Any]] = []
        for idx, rec in enumerate(records):
            row = dict(rec)
            row[entity_col] = entity_ids[idx]
            row[ts_col] = timestamps[idx]
            row["category"] = categories[idx]
            row["imputed_amount"] = float(imputed_values[idx])
            row[f"rolling_{t_cfg.rolling_agg}_amount"] = float(rolling_vals[idx])
            row["category_hash_bucket"] = int(category_buckets[idx])
            enriched.append(row)

        return enriched

    def transform_single_with_history(
        self,
        event: Dict[str, Any],
        history_events: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Transforms a single real-time event using prior entity history via the exact same kernels."""
        combined = list(history_events) + [event]
        transformed_all = self.transform_records(combined)
        return transformed_all[-1]