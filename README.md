\# High-Throughput Feature Store \& Skew Validator



A hybrid \*\*Rust (PyO3)\*\* and \*\*Python\*\* online/offline feature transformation engine built to eliminate training-serving skew by executing identical deterministic feature logic across batch ETL and real-time inference.



\## Architecture Overview



1\. \*\*Rust Transformation Kernels (`src/lib.rs`, `src/kernels.rs`)\*\*: Compiled via `maturin` into a native Python extension (`\_feature\_store\_core`) using PyO3. Provides fast, deterministic functions for missingness imputation, sliding-window rolling aggregations, and categorical feature hashing.

2\. \*\*Shared Python Transformation Layer (`feature\_store/transformations.py`)\*\*: Wraps the Rust kernels for both batch record lists (`transform\_records`) and single-event live inference (`transform\_single\_with\_history`).

3\. \*\*Offline Feature Store (`feature\_store/offline\_store.py`)\*\*: Persists batch-computed feature tables to \*\*Apache Parquet\*\* via `pyarrow` with enforced schema types.

4\. \*\*Online Feature Store (`feature\_store/online\_store.py`)\*\*: Serves low-latency entity feature lookups from \*\*SQLite\*\* (default local store) or \*\*PostgreSQL\*\* (`psycopg`).

5\. \*\*Skew-Parity Validator (`feature\_store/skew\_validator.py`)\*\*: Compares offline Parquet records against online store feature vectors by entity and timestamp, checking absolute and relative numerical tolerances as well as exact categorical/hash bucket parity.



\## Tech Stack



\- \*\*Rust + PyO3 (`pyo3 = "0.22"`)\*\*: Native high-throughput feature computation kernels.

\- \*\*Maturin\*\*: Builds and installs the Rust extension directly into the Python environment.

\- \*\*Python 3.9+\*\*: Orchestration, batch ETL, serving interface, CLI, and skew validation.

\- \*\*Apache Parquet (`pyarrow`)\*\*: Columnar offline storage for training datasets and skew audits.

\- \*\*SQLite / PostgreSQL\*\*: Online low-latency feature store backends.



\## Rust PyO3 Kernels



\- \*\*Missingness Imputation (`impute\_missing`)\*\*: Replaces `None`, `NaN`, or non-finite values using `mean`, `median`, `constant`, or `forward\_fill`, optionally partitioned by `group\_keys` (such as `entity\_id`) while preserving row ordering.

\- \*\*Rolling Aggregations (`rolling\_aggregation`)\*\*: Computes time-windowed aggregations (`sum`, `mean`, `min`, `max`, `count`) over `\[event\_timestamp - window\_seconds, event\_timestamp]`, supporting per-entity partitioning via a deque sliding window.

\- \*\*Categorical Hashing (`hash\_categorical`)\*\*: Applies a deterministic 64-bit SplitMix64 hash mixer with a configurable `seed` and maps results into `\[0, num\_buckets)` without relying on randomized per-process hash seeds.



\## Build \& Setup Instructions



\### Prerequisites



\- Rust toolchain (`rustc`, `cargo`)

\- Python `>= 3.9` and `pip`

\- Optional: PostgreSQL server + `psycopg\[binary]` for PostgreSQL online storage



\### Install \& Compile Rust Extension



```bash

python -m venv .venv

source .venv/bin/activate

pip install --upgrade pip maturin pytest pyarrow numpy

maturin develop --release

