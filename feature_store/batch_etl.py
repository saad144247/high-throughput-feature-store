"""Batch ETL pipeline writing identical Rust-transformed features to Parquet and Online Store."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from feature_store.config import FeatureStoreConfig, load_config
from feature_store.offline_store import ParquetOfflineStore
from feature_store.online_store import OnlineFeatureStore, create_online_store
from feature_store.transformations import FeatureTransformer


class BatchETLPipeline:
    """Runs batch transformations and materializes features to offline & online stores."""

    def __init__(
        self,
        config: Optional[FeatureStoreConfig] = None,
        transformer: Optional[FeatureTransformer] = None,
        offline_store: Optional[ParquetOfflineStore] = None,
        online_store: Optional[OnlineFeatureStore] = None,
    ) -> None:
        self.config = config or load_config()
        self.transformer = transformer or FeatureTransformer(self.config)
        self.offline_store = offline_store or ParquetOfflineStore(self.config)
        self.online_store = online_store or create_online_store(self.config)

    def run(
        self,
        raw_records: List[Dict[str, Any]],
        batch_name: str = "batch",
    ) -> Tuple[Path, int]:
        """Transforms raw records, persists Parquet snapshot, and upserts online features."""
        transformed = self.transformer.transform_records(raw_records)
        agg_col = f"rolling_{self.config.transformations.rolling_agg}_amount"

        normalized_rows: List[Dict[str, Any]] = []
        for row in transformed:
            item = dict(row)
            item["rolling_feature_value"] = float(row[agg_col])
            normalized_rows.append(item)

        parquet_path = self.offline_store.write_features(normalized_rows, batch_name=batch_name)
        upserted = self.online_store.upsert_features(normalized_rows)
        return parquet_path, upserted