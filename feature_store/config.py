"""Configuration loader for the feature store and skew validator."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


@dataclass
class OfflineConfig:
    parquet_dir: str = "data/offline_parquet"
    compression: str = "snappy"


@dataclass
class OnlineConfig:
    dsn: str = "sqlite:///data/online_features.db"
    table_name: str = "online_features"


@dataclass
class TransformationConfig:
    imputation_strategy: str = "mean"
    imputation_constant: float = 0.0
    rolling_window_seconds: int = 3600
    rolling_agg: str = "sum"
    hash_num_buckets: int = 1024
    hash_seed: int = 11400714819323198485


@dataclass
class SkewValidationConfig:
    abs_tolerance: float = 1e-6
    rel_tolerance: float = 1e-5


@dataclass
class FeatureStoreConfig:
    feature_set: str = "user_activity_v1"
    entity_key: str = "entity_id"
    timestamp_key: str = "event_timestamp"
    offline: OfflineConfig = field(default_factory=OfflineConfig)
    online: OnlineConfig = field(default_factory=OnlineConfig)
    transformations: TransformationConfig = field(default_factory=TransformationConfig)
    skew_validation: SkewValidationConfig = field(default_factory=SkewValidationConfig)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "FeatureStoreConfig":
        fs = raw.get("feature_store", {})
        off = raw.get("offline", {})
        onl = raw.get("online", {})
        trf = raw.get("transformations", {})
        skw = raw.get("skew_validation", {})

        return cls(
            feature_set=str(fs.get("feature_set", "user_activity_v1")),
            entity_key=str(fs.get("entity_key", "entity_id")),
            timestamp_key=str(fs.get("timestamp_key", "event_timestamp")),
            offline=OfflineConfig(
                parquet_dir=str(off.get("parquet_dir", "data/offline_parquet")),
                compression=str(off.get("compression", "snappy")),
            ),
            online=OnlineConfig(
                dsn=str(onl.get("dsn", "sqlite:///data/online_features.db")),
                table_name=str(onl.get("table_name", "online_features")),
            ),
            transformations=TransformationConfig(
                imputation_strategy=str(trf.get("imputation_strategy", "mean")),
                imputation_constant=float(trf.get("imputation_constant", 0.0)),
                rolling_window_seconds=int(trf.get("rolling_window_seconds", 3600)),
                rolling_agg=str(trf.get("rolling_agg", "sum")),
                hash_num_buckets=int(trf.get("hash_num_buckets", 1024)),
                hash_seed=int(trf.get("hash_seed", 11400714819323198485)),
            ),
            skew_validation=SkewValidationConfig(
                abs_tolerance=float(skw.get("abs_tolerance", 1e-6)),
                rel_tolerance=float(skw.get("rel_tolerance", 1e-5)),
            ),
        )


def load_config(config_path: str | Path | None = None) -> FeatureStoreConfig:
    """Loads TOML configuration and applies environment variable overrides."""
    resolved_path = Path(
        config_path
        or os.environ.get("FEATURE_STORE_CONFIG")
        or "config/feature_store.toml"
    )
    cfg = FeatureStoreConfig()
    if resolved_path.exists():
        with resolved_path.open("rb") as f:
            data = tomllib.load(f)
        cfg = FeatureStoreConfig.from_dict(data)

    if env_dsn := os.environ.get("FEATURE_STORE_ONLINE_DSN"):
        cfg.online.dsn = env_dsn
    if env_offline := os.environ.get("FEATURE_STORE_OFFLINE_DIR"):
        cfg.offline.parquet_dir = env_offline

    return cfg