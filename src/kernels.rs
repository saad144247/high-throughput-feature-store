use pyo3::exceptions::PyValueError;
use pyo3::PyResult;
use std::collections::{HashMap, VecDeque};

/// Deterministic 64-bit SplitMix64 finalizer for platform-independent hashing.
#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Deterministic 64-bit hash over UTF-8 bytes combined with a seed.
#[inline]
pub fn hash_bytes_seeded(bytes: &[u8], seed: u64) -> u64 {
    let mut state = mix64(seed ^ (bytes.len() as u64).wrapping_mul(0x9e3779b97f4a7c15));
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let word = u64::from_le_bytes(buf);
        state = mix64(state ^ word);
    }
    state
}

fn compute_median(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 0 {
        (vals[mid - 1] + vals[mid]) / 2.0
    } else {
        vals[mid]
    }
}

fn compute_mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let sum: f64 = vals.iter().sum();
    sum / (vals.len() as f64)
}

fn is_valid_number(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

/// Imputes missing (`None` or NaN/inf) float values across an entire slice or per group key.
pub fn impute_missing_impl(
    values: Vec<Option<f64>>,
    strategy: &str,
    fill_value: Option<f64>,
    group_keys: Option<Vec<String>>,
) -> PyResult<Vec<f64>> {
    if let Some(ref keys) = group_keys {
        if keys.len() != values.len() {
            return Err(PyValueError::new_err(
                "group_keys length must match values length",
            ));
        }
    }

    let strategy_lower = strategy.to_ascii_lowercase();
    match strategy_lower.as_str() {
        "mean" | "median" | "constant" | "forward_fill" => {}
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unsupported imputation strategy '{}'. Expected one of: mean, median, constant, forward_fill",
                strategy
            )));
        }
    }

    if strategy_lower == "constant" && fill_value.is_none() {
        return Err(PyValueError::new_err(
            "fill_value must be provided when strategy is 'constant'",
        ));
    }

    let fallback_const = fill_value.unwrap_or(0.0);

    // Group-aware imputation
    if let Some(keys) = group_keys {
        let mut grouped_valid: HashMap<String, Vec<f64>> = HashMap::new();
        for (idx, raw) in values.iter().enumerate() {
            if let Some(num) = is_valid_number(*raw) {
                grouped_valid
                    .entry(keys[idx].clone())
                    .or_default()
                    .push(num);
            }
        }

        let mut grouped_fill: HashMap<String, f64> = HashMap::new();
        for (k, mut valid_vals) in grouped_valid {
            let fill = match strategy_lower.as_str() {
                "mean" => compute_mean(&valid_vals),
                "median" => compute_median(&mut valid_vals),
                "constant" => fallback_const,
                "forward_fill" => fallback_const,
                _ => unreachable!(),
            };
            grouped_fill.insert(k, fill);
        }

        let mut last_seen_by_group: HashMap<String, f64> = HashMap::new();
        let mut out = Vec::with_capacity(values.len());

        for (idx, raw) in values.into_iter().enumerate() {
            let key = &keys[idx];
            if let Some(num) = is_valid_number(raw) {
                last_seen_by_group.insert(key.clone(), num);
                out.push(num);
            } else if strategy_lower == "forward_fill" {
                if let Some(&prev) = last_seen_by_group.get(key) {
                    out.push(prev);
                } else {
                    let group_default = grouped_fill.get(key).copied().unwrap_or(fallback_const);
                    out.push(group_default);
                }
            } else {
                let group_val = grouped_fill.get(key).copied().unwrap_or(fallback_const);
                out.push(group_val);
            }
        }

        return Ok(out);
    }

    // Global imputation
    let global_fill = match strategy_lower.as_str() {
        "mean" => {
            let valid: Vec<f64> = values.iter().filter_map(|v| is_valid_number(*v)).collect();
            compute_mean(&valid)
        }
        "median" => {
            let mut valid: Vec<f64> = values.iter().filter_map(|v| is_valid_number(*v)).collect();
            compute_median(&mut valid)
        }
        "constant" => fallback_const,
        "forward_fill" => fallback_const,
        _ => unreachable!(),
    };

    let mut out = Vec::with_capacity(values.len());
    let mut last_valid: Option<f64> = None;

    for raw in values {
        if let Some(num) = is_valid_number(raw) {
            last_valid = Some(num);
            out.push(num);
        } else if strategy_lower == "forward_fill" {
            out.push(last_valid.unwrap_or(global_fill));
        } else {
            out.push(global_fill);
        }
    }

    Ok(out)
}

/// Computes rolling time-window aggregations over `[timestamp - window_seconds, timestamp]`.
/// Supports optional entity partitioning while returning outputs aligned to input indices.
pub fn rolling_aggregation_impl(
    timestamps: Vec<i64>,
    values: Vec<f64>,
    window_seconds: i64,
    agg: &str,
    entity_ids: Option<Vec<String>>,
) -> PyResult<Vec<f64>> {
    if timestamps.len() != values.len() {
        return Err(PyValueError::new_err(
            "timestamps and values must have the same length",
        ));
    }
    if window_seconds < 0 {
        return Err(PyValueError::new_err(
            "window_seconds must be non-negative",
        ));
    }
    if let Some(ref entities) = entity_ids {
        if entities.len() != timestamps.len() {
            return Err(PyValueError::new_err(
                "entity_ids length must match timestamps length",
            ));
        }
    }

    let agg_lower = agg.to_ascii_lowercase();
    match agg_lower.as_str() {
        "sum" | "mean" | "min" | "max" | "count" => {}
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unsupported rolling aggregation '{}'. Expected one of: sum, mean, min, max, count",
                agg
            )));
        }
    }

    let n = timestamps.len();
    let mut output = vec![0.0_f64; n];
    if n == 0 {
        return Ok(output);
    }

    // Partition indices by entity (or single default partition if entity_ids is None)
    let mut partitions: HashMap<String, Vec<usize>> = HashMap::new();
    for idx in 0..n {
        let key = match &entity_ids {
            Some(ents) => ents[idx].clone(),
            None => "__default__".to_string(),
        };
        partitions.entry(key).or_default().push(idx);
    }

    for (_entity, mut indices) in partitions {
        // Sort chronologically by timestamp, breaking ties by original index
        indices.sort_by(|&a, &b| {
            timestamps[a]
                .cmp(&timestamps[b])
                .then_with(|| a.cmp(&b))
        });

        // Deque stores (timestamp, value) inside active window
        let mut window: VecDeque<(i64, f64)> = VecDeque::new();
        let mut running_sum = 0.0_f64;

        for &orig_idx in &indices {
            let ts = timestamps[orig_idx];
            let val = values[orig_idx];
            let cutoff = ts.saturating_sub(window_seconds);

            while let Some(&(front_ts, front_val)) = window.front() {
                if front_ts < cutoff {
                    window.pop_front();
                    running_sum -= front_val;
                } else {
                    break;
                }
            }

            window.push_back((ts, val));
            running_sum += val;

            let agg_val = match agg_lower.as_str() {
                "sum" => running_sum,
                "count" => window.len() as f64,
                "mean" => running_sum / (window.len() as f64),
                "min" => window
                    .iter()
                    .map(|&(_, v)| v)
                    .fold(f64::INFINITY, f64::min),
                "max" => window
                    .iter()
                    .map(|&(_, v)| v)
                    .fold(f64::NEG_INFINITY, f64::max),
                _ => unreachable!(),
            };

            output[orig_idx] = agg_val;
        }
    }

    Ok(output)
}

/// Deterministically hashes categorical strings into bucket indices `[0, num_buckets)`.
pub fn hash_categorical_impl(
    categories: Vec<String>,
    num_buckets: usize,
    seed: Option<u64>,
) -> PyResult<Vec<usize>> {
    if num_buckets == 0 {
        return Err(PyValueError::new_err(
            "num_buckets must be greater than 0",
        ));
    }

    let effective_seed = seed.unwrap_or(0x9E3779B97F4A7C15);
    let buckets_u64 = num_buckets as u64;

    let hashed = categories
        .into_iter()
        .map(|cat| {
            let h = hash_bytes_seeded(cat.as_bytes(), effective_seed);
            (h % buckets_u64) as usize
        })
        .collect();

    Ok(hashed)
}