"""Integration tests for Parquet offline store, SQLite online store, ETL, and skew validator."""

from pathlib import Path

from feature_store.batch_etl import BatchETLPipeline
from feature_store.config import FeatureStoreConfig, OfflineConfig, OnlineConfig, SkewValidationConfig
from feature_store.offline_store import ParquetOfflineStore
from feature_store.online_store import SQLiteOnlineStore
from feature_store.serving import FeatureServingService
from feature_store.skew_validator import SkewValidator


def test_end_to_end_zero_skew(tmp_path: Path):
    cfg = FeatureStoreConfig(
        offline=OfflineConfig(parquet_dir=str(tmp_path / "parquet")),
        online=OnlineConfig(dsn=f"sqlite:///{tmp_path / 'online.db'}", table_name="online_features"),
        skew_validation=SkewValidationConfig(abs_tolerance=1e-9, rel_tolerance=1e-9),
    )

    offline = ParquetOfflineStore(cfg)
    online = SQLiteOnlineStore(tmp_path / "online.db", table_name="online_features")
    etl = BatchETLPipeline(config=cfg, offline_store=offline, online_store=online)

    events = [
        {"entity_id": "u1", "event_timestamp": 1000, "amount": 20.0, "category": "books"},
        {"entity_id": "u1", "event_timestamp": 1050, "amount": None, "category": "books"},
        {"entity_id": "u2", "event_timestamp": 1010, "amount": 40.0, "category": "games"},
    ]

    parquet_path, count = etl.run(events, batch_name="run_1")
    assert parquet_path.exists()
    assert count == 3

    validator = SkewValidator(config=cfg, offline_store=offline, online_store=online)
    report = validator.validate(batch_name="run_1")
    assert report.is_skew_free is True
    assert report.total_offline_rows == 3
    assert report.matched_online_rows == 3
    assert report.missing_online_rows == 0

    serving = FeatureServingService(config=cfg, online_store=online)
    fetched = serving.get_online_features("u1", event_timestamp=1050)
    assert fetched is not None
    assert fetched["category_hash_bucket"] == offline.read_features("run_1")[1]["category_hash_bucket"]

    online.close()


def test_skew_validator_detects_drift(tmp_path: Path):
    cfg = FeatureStoreConfig(
        offline=OfflineConfig(parquet_dir=str(tmp_path / "parquet")),
        online=OnlineConfig(dsn=f"sqlite:///{tmp_path / 'online.db'}", table_name="online_features"),
        skew_validation=SkewValidationConfig(abs_tolerance=1e-6, rel_tolerance=1e-6),
    )

    offline = ParquetOfflineStore(cfg)
    online = SQLiteOnlineStore(tmp_path / "online.db", table_name="online_features")
    etl = BatchETLPipeline(config=cfg, offline_store=offline, online_store=online)

    events = [{"entity_id": "u1", "event_timestamp": 2000, "amount": 50.0, "category": "tech"}]
    etl.run(events, batch_name="run_drift")
    expected_bucket = offline.read_features("run_drift")[0]["category_hash_bucket"]

    # Introduce intentional online drift on imputed_amount only
    online.upsert_features(
        [
            {
                "entity_id": "u1",
                "event_timestamp": 2000,
                "category": "tech",
                "imputed_amount": 999.0,
                "rolling_feature_value": 50.0,
                "category_hash_bucket": expected_bucket,
            }
        ]
    )

    validator = SkewValidator(config=cfg, offline_store=offline, online_store=online)
    report = validator.validate(batch_name="run_drift")
    assert report.is_skew_free is False
    assert report.metrics["imputed_amount"].mismatched_count == 1
    assert len(report.sample_mismatches) == 1

    online.close()