"""CLI for running batch ETL, skew-parity validation, lookups, and serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from feature_store.batch_etl import BatchETLPipeline
from feature_store.config import load_config
from feature_store.serving import FeatureServingService
from feature_store.skew_validator import SkewValidator


def _sample_events() -> List[Dict[str, Any]]:
    base_ts = 1735689600
    return [
        {"entity_id": "user_1", "event_timestamp": base_ts + 0, "amount": 25.0, "category": "electronics"},
        {"entity_id": "user_1", "event_timestamp": base_ts + 60, "amount": None, "category": "electronics"},
        {"entity_id": "user_1", "event_timestamp": base_ts + 120, "amount": 15.0, "category": "books"},
        {"entity_id": "user_2", "event_timestamp": base_ts + 30, "amount": 100.0, "category": "grocery"},
        {"entity_id": "user_2", "event_timestamp": base_ts + 90, "amount": None, "category": "grocery"},
    ]


def cmd_etl(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    etl = BatchETLPipeline(config=cfg)
    if args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as f:
            records = json.load(f)
    else:
        records = _sample_events()
    parquet_path, count = etl.run(records, batch_name=args.batch_name)
    print(json.dumps({"parquet_path": str(parquet_path), "rows_processed": count}, indent=2))
    return 0


def cmd_validate_skew(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    validator = SkewValidator(config=cfg)
    report = validator.validate(batch_name=args.batch_name)
    payload = {
        "is_skew_free": report.is_skew_free,
        "total_offline_rows": report.total_offline_rows,
        "matched_online_rows": report.matched_online_rows,
        "missing_online_rows": report.missing_online_rows,
        "metrics": {
            k: {
                "compared_count": v.compared_count,
                "mismatched_count": v.mismatched_count,
                "max_abs_diff": v.max_abs_diff,
                "mean_abs_diff": v.mean_abs_diff,
                "max_rel_diff": v.max_rel_diff,
                "passed": v.passed,
            }
            for k, v in report.metrics.items()
        },
        "sample_mismatches": report.sample_mismatches,
    }
    print(json.dumps(payload, indent=2))
    return 0 if report.is_skew_free else 1


def cmd_lookup(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    svc = FeatureServingService(config=cfg)
    vec = svc.get_online_features(args.entity_id, event_timestamp=args.timestamp)
    print(json.dumps(vec, indent=2))
    return 0 if vec is not None else 1


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Feature Store & Skew Validator CLI")
    parser.add_argument("--config", default=None, help="Path to feature_store.toml")
    sub = parser.add_subparsers(dest="command", required=True)

    etl_p = sub.add_parser("etl", help="Run batch ETL into Parquet and online store")
    etl_p.add_argument("--batch-name", default="batch")
    etl_p.add_argument("--input-json", default=None)
    etl_p.set_defaults(func=cmd_etl)

    val_p = sub.add_parser("validate-skew", help="Compare offline Parquet vs online store")
    val_p.add_argument("--batch-name", default=None)
    val_p.set_defaults(func=cmd_validate_skew)

    look_p = sub.add_parser("lookup", help="Fetch online features for an entity")
    look_p.add_argument("entity_id")
    look_p.add_argument("--timestamp", type=int, default=None)
    look_p.set_defaults(func=cmd_lookup)

    parsed = parser.parse_args(argv)
    return parsed.func(parsed)


if __name__ == "__main__":
    sys.exit(main())