"""Bridge to the compiled Rust PyO3 extension `_feature_store_core` with Python fallback."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

try:
    from feature_store import _feature_store_core as _core  # type: ignore

    _HAS_RUST_CORE = True
except ImportError:
    _core = None
    _HAS_RUST_CORE = False


def _mix64(z: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    z &= mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def _hash_bytes_seeded(data: bytes, seed: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    state = _mix64((seed ^ (len(data) * 0x9E3779B97F4A7C15)) & mask)
    for i in range(0, len(data), 8):
        chunk = data[i : i + 8].ljust(8, b"\x00")
        word = int.from_bytes(chunk, byteorder="little", signed=False)
        state = _mix64(state ^ word)
    return state


def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    mid = len(s) // 2
    if len(s) % 2 == 0:
        return (s[mid - 1] + s[mid]) / 2.0
    return s[mid]


def _mean(vals: List[float]) -> float:
    if not vals:
        return 0.0
    return sum(vals) / float(len(vals))


def _py_impute_missing(
    values: Sequence[Optional[float]],
    strategy: str = "mean",
    fill_value: Optional[float] = None,
    group_keys: Optional[Sequence[str]] = None,
) -> List[float]:
    if group_keys is not None and len(group_keys) != len(values):
        raise ValueError("group_keys length must match values length")

    strat = strategy.lower()
    if strat not in {"mean", "median", "constant", "forward_fill"}:
        raise ValueError(f"Unsupported imputation strategy '{strategy}'")
    if strat == "constant" and fill_value is None:
        raise ValueError("fill_value must be provided when strategy is 'constant'")

    fallback = float(fill_value) if fill_value is not None else 0.0
    cleaned: List[Optional[float]] = [
        None if (v is None or not math.isfinite(float(v))) else float(v)
        for v in values
    ]

    if group_keys is not None:
        keys = [str(k) for k in group_keys]
        grouped_valid: Dict[str, List[float]] = defaultdict(list)
        for idx, val in enumerate(cleaned):
            if val is not None:
                grouped_valid[keys[idx]].append(val)

        grouped_fill: Dict[str, float] = {}
        for k, gvals in grouped_valid.items():
            if strat == "mean":
                grouped_fill[k] = _mean(gvals)
            elif strat == "median":
                grouped_fill[k] = _median(gvals)
            else:
                grouped_fill[k] = fallback

        last_seen: Dict[str, float] = {}
        out: List[float] = []
        for idx, val in enumerate(cleaned):
            k = keys[idx]
            if val is not None:
                last_seen[k] = val
                out.append(val)
            elif strat == "forward_fill":
                out.append(last_seen.get(k, grouped_fill.get(k, fallback)))
            else:
                out.append(grouped_fill.get(k, fallback))
        return out

    valid_all = [v for v in cleaned if v is not None]
    if strat == "mean":
        global_fill = _mean(valid_all)
    elif strat == "median":
        global_fill = _median(valid_all)
    else:
        global_fill = fallback

    out_global: List[float] = []
    last_val: Optional[float] = None
    for val in cleaned:
        if val is not None:
            last_val = val
            out_global.append(val)
        elif strat == "forward_fill":
            out_global.append(last_val if last_val is not None else global_fill)
        else:
            out_global.append(global_fill)
    return out_global


def _py_rolling_aggregation(
    timestamps: Sequence[int],
    values: Sequence[float],
    window_seconds: int,
    agg: str = "sum",
    entity_ids: Optional[Sequence[str]] = None,
) -> List[float]:
    if len(timestamps) != len(values):
        raise ValueError("timestamps and values must have the same length")
    if int(window_seconds) < 0:
        raise ValueError("window_seconds must be non-negative")
    if entity_ids is not None and len(entity_ids) != len(timestamps):
        raise ValueError("entity_ids length must match timestamps length")

    agg_mode = agg.lower()
    if agg_mode not in {"sum", "mean", "min", "max", "count"}:
        raise ValueError(f"Unsupported rolling aggregation '{agg}'")

    n = len(timestamps)
    output = [0.0] * n
    if n == 0:
        return output

    ts_list = [int(t) for t in timestamps]
    val_list = [float(v) for v in values]
    win = int(window_seconds)

    partitions: Dict[str, List[int]] = defaultdict(list)
    for idx in range(n):
        key = str(entity_ids[idx]) if entity_ids is not None else "__default__"
        partitions[key].append(idx)

    for _entity, indices in partitions.items():
        indices.sort(key=lambda idx: (ts_list[idx], idx))
        window: Deque[Tuple[int, float]] = deque()
        running_sum = 0.0

        for orig_idx in indices:
            ts = ts_list[orig_idx]
            val = val_list[orig_idx]
            cutoff = ts - win

            while window and window[0][0] < cutoff:
                _, old_val = window.popleft()
                running_sum -= old_val

            window.append((ts, val))
            running_sum += val

            if agg_mode == "sum":
                output[orig_idx] = running_sum
            elif agg_mode == "count":
                output[orig_idx] = float(len(window))
            elif agg_mode == "mean":
                output[orig_idx] = running_sum / float(len(window))
            elif agg_mode == "min":
                output[orig_idx] = min(v for _, v in window)
            elif agg_mode == "max":
                output[orig_idx] = max(v for _, v in window)

    return output


def _py_hash_categorical(
    categories: Sequence[str],
    num_buckets: int = 1024,
    seed: Optional[int] = None,
) -> List[int]:
    if int(num_buckets) <= 0:
        raise ValueError("num_buckets must be greater than 0")
    eff_seed = int(seed) if seed is not None else 0x9E3779B97F4A7C15
    buckets = int(num_buckets)
    return [
        _hash_bytes_seeded(str(cat).encode("utf-8"), eff_seed) % buckets
        for cat in categories
    ]


def impute_missing(
    values: Sequence[Optional[float]],
    strategy: str = "mean",
    fill_value: Optional[float] = None,
    group_keys: Optional[Sequence[str]] = None,
) -> List[float]:
    normalized: List[Optional[float]] = [
        None if (v is None or not math.isfinite(float(v))) else float(v)
        for v in values
    ]
    grouped_list = list(group_keys) if group_keys is not None else None
    if _HAS_RUST_CORE and _core is not None:
        return list(
            _core.impute_missing(
                normalized,
                strategy=strategy,
                fill_value=float(fill_value) if fill_value is not None else None,
                group_keys=grouped_list,
            )
        )
    return _py_impute_missing(
        normalized,
        strategy=strategy,
        fill_value=fill_value,
        group_keys=grouped_list,
    )


def rolling_aggregation(
    timestamps: Sequence[int],
    values: Sequence[float],
    window_seconds: int,
    agg: str = "sum",
    entity_ids: Optional[Sequence[str]] = None,
) -> List[float]:
    ts_list = [int(t) for t in timestamps]
    val_list = [float(v) for v in values]
    ent_list = list(entity_ids) if entity_ids is not None else None
    if _HAS_RUST_CORE and _core is not None:
        return list(
            _core.rolling_aggregation(
                ts_list,
                val_list,
                int(window_seconds),
                agg=agg,
                entity_ids=ent_list,
            )
        )
    return _py_rolling_aggregation(
        ts_list,
        val_list,
        int(window_seconds),
        agg=agg,
        entity_ids=ent_list,
    )


def hash_categorical(
    categories: Sequence[str],
    num_buckets: int = 1024,
    seed: Optional[int] = None,
) -> List[int]:
    cat_list = [str(c) for c in categories]
    if _HAS_RUST_CORE and _core is not None:
        return list(
            _core.hash_categorical(
                cat_list,
                num_buckets=int(num_buckets),
                seed=int(seed) if seed is not None else None,
            )
        )
    return _py_hash_categorical(
        cat_list,
        num_buckets=int(num_buckets),
        seed=seed,
    )