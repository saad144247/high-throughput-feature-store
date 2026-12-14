use pyo3::prelude::*;

mod kernels;

/// Imputes missing (`None` or NaN/inf) values using `mean`, `median`, `constant`, or `forward_fill`.
#[pyfunction]
#[pyo3(signature = (values, strategy="mean", fill_value=None, group_keys=None))]
fn impute_missing(
    values: Vec<Option<f64>>,
    strategy: &str,
    fill_value: Option<f64>,
    group_keys: Option<Vec<String>>,
) -> PyResult<Vec<f64>> {
    kernels::impute_missing_impl(values, strategy, fill_value, group_keys)
}

/// Computes time-windowed rolling aggregations (`sum`, `mean`, `min`, `max`, `count`).
#[pyfunction]
#[pyo3(signature = (timestamps, values, window_seconds, agg="sum", entity_ids=None))]
fn rolling_aggregation(
    timestamps: Vec<i64>,
    values: Vec<f64>,
    window_seconds: i64,
    agg: &str,
    entity_ids: Option<Vec<String>>,
) -> PyResult<Vec<f64>> {
    kernels::rolling_aggregation_impl(timestamps, values, window_seconds, agg, entity_ids)
}

/// Deterministically hashes categorical strings into `[0, num_buckets)`.
#[pyfunction]
#[pyo3(signature = (categories, num_buckets=1024, seed=None))]
fn hash_categorical(
    categories: Vec<String>,
    num_buckets: usize,
    seed: Option<u64>,
) -> PyResult<Vec<usize>> {
    kernels::hash_categorical_impl(categories, num_buckets, seed)
}

/// Python native extension module `_feature_store_core`.
#[pymodule]
fn _feature_store_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(impute_missing, m)?)?;
    m.add_function(wrap_pyfunction!(rolling_aggregation, m)?)?;
    m.add_function(wrap_pyfunction!(hash_categorical, m)?)?;
    Ok(())
}