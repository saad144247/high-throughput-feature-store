"""Online low-latency feature store supporting SQLite and PostgreSQL."""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from feature_store.config import FeatureStoreConfig, load_config


class OnlineFeatureStore(ABC):
    """Abstract interface for low-latency point-in-time / latest entity feature lookups."""

    @abstractmethod
    def upsert_features(self, rows: List[Dict[str, Any]]) -> int:
        """Upserts feature rows into the online store and returns count written."""

    @abstractmethod
    def get_feature_vector(
        self,
        entity_id: str,
        event_timestamp: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retrieves feature vector for an entity (optionally at or before `event_timestamp`)."""

    @abstractmethod
    def batch_lookup(
        self,
        keys: List[Tuple[str, int]],
    ) -> Dict[Tuple[str, int], Optional[Dict[str, Any]]]:
        """Retrieves feature vectors for multiple `(entity_id, event_timestamp)` pairs."""

    @abstractmethod
    def close(self) -> None:
        """Closes underlying database connection/pool."""


class SQLiteOnlineStore(OnlineFeatureStore):
    """SQLite-backed online feature store for local development, testing, and edge serving."""

    def __init__(self, db_path: str | Path, table_name: str = "online_features") -> None:
        self.table_name = _validate_identifier(table_name)
        if str(db_path) == ":memory:":
            self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            path_obj = Path(db_path)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(path_obj), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        sql = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            entity_id TEXT NOT NULL,
            event_timestamp INTEGER NOT NULL,
            category TEXT NOT NULL,
            imputed_amount REAL NOT NULL,
            rolling_feature_value REAL NOT NULL,
            category_hash_bucket INTEGER NOT NULL,
            PRIMARY KEY (entity_id, event_timestamp)
        );
        CREATE INDEX IF NOT EXISTS idx_{self.table_name}_entity_ts
            ON {self.table_name} (entity_id, event_timestamp DESC);
        """
        with self.conn:
            self.conn.executescript(sql)

    def upsert_features(self, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        sql = f"""
        INSERT INTO {self.table_name} (
            entity_id, event_timestamp, category,
            imputed_amount, rolling_feature_value, category_hash_bucket
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(entity_id, event_timestamp) DO UPDATE SET
            category = excluded.category,
            imputed_amount = excluded.imputed_amount,
            rolling_feature_value = excluded.rolling_feature_value,
            category_hash_bucket = excluded.category_hash_bucket;
        """
        payload = [
            (
                str(r["entity_id"]),
                int(r["event_timestamp"]),
                str(r.get("category", "unknown")),
                float(r["imputed_amount"]),
                float(r.get("rolling_feature_value", r.get("rolling_sum_amount", 0.0))),
                int(r["category_hash_bucket"]),
            )
            for r in rows
        ]
        with self.conn:
            self.conn.executemany(sql, payload)
        return len(payload)

    def get_feature_vector(
        self,
        entity_id: str,
        event_timestamp: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        if event_timestamp is not None:
            sql = f"""
            SELECT entity_id, event_timestamp, category,
                   imputed_amount, rolling_feature_value, category_hash_bucket
            FROM {self.table_name}
            WHERE entity_id = ? AND event_timestamp <= ?
            ORDER BY event_timestamp DESC
            LIMIT 1;
            """
            cur = self.conn.execute(sql, (str(entity_id), int(event_timestamp)))
        else:
            sql = f"""
            SELECT entity_id, event_timestamp, category,
                   imputed_amount, rolling_feature_value, category_hash_bucket
            FROM {self.table_name}
            WHERE entity_id = ?
            ORDER BY event_timestamp DESC
            LIMIT 1;
            """
            cur = self.conn.execute(sql, (str(entity_id),))

        row = cur.fetchone()
        return dict(row) if row is not None else None

    def batch_lookup(
        self,
        keys: List[Tuple[str, int]],
    ) -> Dict[Tuple[str, int], Optional[Dict[str, Any]]]:
        results: Dict[Tuple[str, int], Optional[Dict[str, Any]]] = {}
        for entity_id, ts in keys:
            results[(entity_id, ts)] = self.get_feature_vector(entity_id, ts)
        return results

    def close(self) -> None:
        self.conn.close()


class PostgresOnlineStore(OnlineFeatureStore):
    """PostgreSQL-backed online feature store for production multi-worker serving."""

    def __init__(self, dsn: str, table_name: str = "online_features") -> None:
        try:
            import psycopg  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "PostgreSQL support requires `psycopg`. Install with `pip install 'feature-store-skew-validator[postgres]'`."
            ) from exc

        self.table_name = _validate_identifier(table_name)
        self.conn = psycopg.connect(dsn)
        self._init_schema()

    def _init_schema(self) -> None:
        sql = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            entity_id TEXT NOT NULL,
            event_timestamp BIGINT NOT NULL,
            category TEXT NOT NULL,
            imputed_amount DOUBLE PRECISION NOT NULL,
            rolling_feature_value DOUBLE PRECISION NOT NULL,
            category_hash_bucket BIGINT NOT NULL,
            PRIMARY KEY (entity_id, event_timestamp)
        );
        CREATE INDEX IF NOT EXISTS idx_{self.table_name}_entity_ts
            ON {self.table_name} (entity_id, event_timestamp DESC);
        """
        with self.conn.cursor() as cur:
            cur.execute(sql)
        self.conn.commit()

    def upsert_features(self, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        sql = f"""
        INSERT INTO {self.table_name} (
            entity_id, event_timestamp, category,
            imputed_amount, rolling_feature_value, category_hash_bucket
        ) VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (entity_id, event_timestamp) DO UPDATE SET
            category = EXCLUDED.category,
            imputed_amount = EXCLUDED.imputed_amount,
            rolling_feature_value = EXCLUDED.rolling_feature_value,
            category_hash_bucket = EXCLUDED.category_hash_bucket;
        """
        payload = [
            (
                str(r["entity_id"]),
                int(r["event_timestamp"]),
                str(r.get("category", "unknown")),
                float(r["imputed_amount"]),
                float(r.get("rolling_feature_value", r.get("rolling_sum_amount", 0.0))),
                int(r["category_hash_bucket"]),
            )
            for r in rows
        ]
        with self.conn.cursor() as cur:
            cur.executemany(sql, payload)
        self.conn.commit()
        return len(payload)

    def get_feature_vector(
        self,
        entity_id: str,
        event_timestamp: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        cols = (
            "entity_id, event_timestamp, category, "
            "imputed_amount, rolling_feature_value, category_hash_bucket"
        )
        with self.conn.cursor() as cur:
            if event_timestamp is not None:
                cur.execute(
                    f"SELECT {cols} FROM {self.table_name} "
                    "WHERE entity_id = %s AND event_timestamp <= %s "
                    "ORDER BY event_timestamp DESC LIMIT 1;",
                    (str(entity_id), int(event_timestamp)),
                )
            else:
                cur.execute(
                    f"SELECT {cols} FROM {self.table_name} "
                    "WHERE entity_id = %s "
                    "ORDER BY event_timestamp DESC LIMIT 1;",
                    (str(entity_id),),
                )
            rec = cur.fetchone()

        if rec is None:
            return None
        return {
            "entity_id": rec[0],
            "event_timestamp": rec[1],
            "category": rec[2],
            "imputed_amount": rec[3],
            "rolling_feature_value": rec[4],
            "category_hash_bucket": rec[5],
        }

    def batch_lookup(
        self,
        keys: List[Tuple[str, int]],
    ) -> Dict[Tuple[str, int], Optional[Dict[str, Any]]]:
        results: Dict[Tuple[str, int], Optional[Dict[str, Any]]] = {}
        for entity_id, ts in keys:
            results[(entity_id, ts)] = self.get_feature_vector(entity_id, ts)
        return results

    def close(self) -> None:
        self.conn.close()


def _validate_identifier(name: str) -> str:
    if not name.replace("_", "").isalnum():
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


def create_online_store(config: Optional[FeatureStoreConfig] = None) -> OnlineFeatureStore:
    """Factory creating SQLiteOnlineStore or PostgresOnlineStore based on `config.online.dsn`."""
    cfg = config or load_config()
    dsn = cfg.online.dsn.strip()
    table = cfg.online.table_name

    if dsn.startswith("sqlite:///"):
        db_part = dsn[len("sqlite:///") :]
        return SQLiteOnlineStore(db_part, table_name=table)
    if dsn.startswith("sqlite://"):
        db_part = dsn[len("sqlite://") :]
        return SQLiteOnlineStore(db_part or ":memory:", table_name=table)
    if dsn.startswith("postgresql://") or dsn.startswith("postgres://"):
        return PostgresOnlineStore(dsn, table_name=table)

    raise ValueError(f"Unsupported online store DSN scheme: {dsn!r}")