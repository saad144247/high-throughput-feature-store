# High-Throughput Feature Store & Skew Validator

A hybrid **Rust (PyO3)** and **Python** online/offline feature transformation engine built to eliminate **training-serving skew** by executing identical deterministic feature logic across batch ETL pipelines and real-time inference serving.

## Why This Matters (Problem & Solution)

In production machine learning systems, feature engineering pipelines often diverge between offline training (historical batch files) and online inference (low-latency live serving). Even minor differences—such as different imputation rules, sliding-window boundary handling, or randomized hash seeds—introduce **training-serving skew** and degrade model accuracy.

This project solves that by:
- Implementing core numerical and categorical feature transformations in **Rust** (`src/kernels.rs`, `src/lib.rs`) and exposing them to Python via **PyO3** (`_feature_store_core`), with a deterministic Python fallback in `feature_store/rust_bridge.py` when native compilation is restricted in an environment.
- Reusing the exact same `FeatureTransformer` logic in both `BatchETLPipeline` (writing **Apache Parquet** offline snapshots and upserting **SQLite / PostgreSQL** online records) and `FeatureServingService` (real-time event transformation and lookup).
- Providing `SkewValidator` to audit offline Parquet records against online store values and report exact numerical and categorical parity metrics.

## System Architecture

```text
Raw Events (Batch / Live Stream)
        │
        ▼
FeatureTransformer (feature_store/transformations.py)
        │
        ├──▶ Rust PyO3 Kernels (_feature_store_core) / Deterministic Bridge
        │      ├── impute_missing()
        │      ├── rolling_aggregation()
        │      └── hash_categorical()
        │
        ├──▶ Batch ETL (feature_store/batch_etl.py)
        │      ├── Offline Store: Apache Parquet (data/offline_parquet/*.parquet)
        │      └── Online Store:  SQLite / PostgreSQL (online_features)
        │
        └──▶ Real-Time Serving (feature_store/serving.py & CLI)
               ├── POST /v1/features/compute
               ├── GET  /v1/features/{entity_id}
               └── SkewValidator (Parquet vs. Online Store parity report)
```
Project Structure
```
high-throughput-feature-store/
├── Cargo.toml
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
├── config/
│   └── feature_store.toml
├── src/
│   ├── lib.rs
│   └── kernels.rs
├── feature_store/
│   ├── __init__.py
│   ├── config.py
│   ├── rust_bridge.py
│   ├── transformations.py
│   ├── offline_store.py
│   ├── online_store.py
│   ├── skew_validator.py
│   ├── batch_etl.py
│   ├── serving.py
│   └── cli.py
└── tests/
    ├── __init__.py
    ├── test_kernels.py
    └── test_store_and_skew.py
```

Tech Stack
Rust + PyO3 (pyo3 = "0.22"): Native high-throughput feature computation kernels (src/kernels.rs, src/lib.rs).

Maturin: Builds and links the Rust extension into the Python environment.

Python 3.9+: Configuration, batch ETL, online serving, CLI, and skew validation (feature_store/).

Apache Parquet (pyarrow): Columnar offline feature storage with enforced PyArrow schemas (feature_store/offline_store.py).

SQLite / PostgreSQL (psycopg): Online feature store backends supporting point-in-time (<= event_timestamp) and latest entity lookups (feature_store/online_store.py).

FastAPI & Uvicorn (Optional): REST API and interactive OpenAPI/Swagger UI (feature_store/serving.py).

Pytest: Unit and integration test suite (tests/).


Rust PyO3 Kernels & Feature Logic

1, Missingness Imputation (impute_missing):

Handles None, NaN, and non-finite floating-point values.

Supports mean, median, constant, and forward_fill strategies.

Supports per-entity/group partitioning via group_keys while keeping row ordering deterministic.

2, Rolling Aggregations (rolling_aggregation):

Computes sliding time-window aggregations (sum, mean, min, max, count) over [event_timestamp - window_seconds, event_timestamp].

Partitions events by entity_id, sorts chronologically by timestamp (breaking ties by original index), and maintains a sliding window deque.

3, Categorical Hashing (hash_categorical):

Uses a deterministic 64-bit SplitMix64 mixing function with a configurable seed and maps strings into [0, num_buckets) without relying on Python's randomized per-process PYTHONHASHSEED.


Offline Store vs. Online Store & Skew-Parity Validator
Offline Store (ParquetOfflineStore): Writes feature batches to data/offline_parquet/ using pyarrow.parquet (FEATURE_SCHEMA) for model training, replay, and auditing.

Online Store (SQLiteOnlineStore / PostgresOnlineStore): Stores (entity_id, event_timestamp) feature vectors with upsert semantics and indexed lookups for low-latency serving.

Skew-Parity Validator (SkewValidator):

Matches offline Parquet rows against online store records by (entity_id, event_timestamp).

Evaluates numeric features (imputed_amount, rolling_feature_value) against configurable abs_tolerance and rel_tolerance thresholds.

Verifies exact equality on categorical/bucket features (category_hash_bucket, category).

Produces a structured SkewReport (is_skew_free, total_offline_rows, matched_online_rows, missing_online_rows, per-feature metrics, and sample_mismatches).

Configuration (config/feature_store.toml)
Key settings can be customized in config/feature_store.toml or overridden via .env / environment variables (FEATURE_STORE_CONFIG, FEATURE_STORE_ONLINE_DSN, FEATURE_STORE_OFFLINE_DIR):

[feature_store]: feature_set, entity_key, timestamp_key

[offline]: parquet_dir, compression

[online]: dsn (sqlite:///data/online_features.db or postgresql://user:password@host:5432/db), table_name

[transformations]: imputation_strategy, imputation_constant, rolling_window_seconds, rolling_agg, hash_num_buckets, hash_seed

[skew_validation]: abs_tolerance, rel_tolerance


Setup & Execution Instructions
1. Create Virtual Environment & Install Dependencies

python -m venv .venv
# On Windows (cmd):
.venv\Scripts\activate
# On macOS / Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install maturin pytest pyarrow numpy
# Optional dependencies for REST API and PostgreSQL:
python -m pip install fastapi uvicorn "psycopg[binary]"

2. Build the Rust PyO3 Extension

python -m maturin develop --release

(Note: If an environment's application-control policy blocks Cargo custom build script executables, feature_store/rust_bridge.py automatically falls back to the equivalent deterministic Python implementations so tests, CLI commands, and API serving continue to run.)

3. Run Tests
python -m pytest -v

4. Run Batch ETL, Skew Validation & Feature Lookup via CLI

python -m feature_store.cli etl --batch-name demo_batch
python -m feature_store.cli validate-skew --batch-name demo_batch
python -m feature_store.cli lookup user_1

5. Run the FastAPI Serving API & Swagger Docs

python -m uvicorn feature_store.serving:create_fastapi_app --factory --host 127.0.0.1 --port 8000 --reload

Open http://127.0.0.1:8000/docs in your browser to test /health, POST /v1/features/compute, and GET /v1/features/{entity_id}.

