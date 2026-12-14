"""Parquet-backed offline feature store for batch training and skew auditing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from feature_store.config import FeatureStoreConfig, load_config


FEATURE_SCHEMA = pa.schema(
    [
        ("entity_id", pa.string()),
        ("event_timestamp", pa.int64()),
        ("category", pa.string()),
        ("imputed_amount", pa.float64()),
        ("rolling_feature_value", pa.float64()),
        ("category_hash_bucket", pa.int64()),
    ]
)


class ParquetOfflineStore:
    """Reads and writes versioned/partitioned feature snapshots in Apache Parquet."""

    def __init__(self, config: Optional[FeatureStoreConfig] = None) -> None:
        self.config = config or load_config()
        self.base_dir = Path(self.config.offline.parquet_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.compression = self.config.offline.compression

    def _normalize_rows(self, rows: List[Dict[str, Any]]) -> Dict[str, List[Any]]:
        agg_col = f"rolling_{self.config.transformations.rolling_agg}_amount"
        columns: Dict[str, List[Any]] = {
            "entity_id": [],
            "event_timestamp": [],
            "category": [],
            "imputed_amount": [],
            "rolling_feature_value": [],
            "category_hash_bucket": [],
        }
        for r in rows:
            columns["entity_id"].append(str(r[self.config.entity_key]))
            columns["event_timestamp"].append(int(r[self.config.timestamp_key]))
            columns["category"].append(str(r.get("category", "unknown")))
            columns["imputed_amount"].append(float(r["imputed_amount"]))
            rolling_val = r.get("rolling_feature_value", r.get(agg_col, 0.0))
            columns["rolling_feature_value"].append(float(rolling_val))
            columns["category_hash_bucket"].append(int(r["category_hash_bucket"]))
        return columns

    def write_features(
        self,
        rows: List[Dict[str, Any]],
        batch_name: str = "batch",
    ) -> Path:
        """Writes feature rows to a Parquet file and returns the file path."""
        cols = self._normalize_rows(rows)
        table = pa.Table.from_pydict(cols, schema=FEATURE_SCHEMA)
        out_path = self.base_dir / f"{self.config.feature_set}_{batch_name}.parquet"
        pq.write_table(table, out_path, compression=self.compression)
        return out_path

    def read_features(self, batch_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Reads feature rows from a specific Parquet batch or all Parquet files in the store."""
        if batch_name is not None:
            target = self.base_dir / f"{self.config.feature_set}_{batch_name}.parquet"
            if not target.exists():
                return []
            table = pq.read_table(target)
            return table.to_pylist()

        files = sorted(self.base_dir.glob("*.parquet"))
        if not files:
            return []

        tables = [pq.read_table(fp) for fp in files]
        combined = pa.concat_tables(tables)
        return combined.to_pylist()