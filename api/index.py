from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

os.environ.setdefault("FEATURE_STORE_ONLINE_DSN", "sqlite:////tmp/online_features.db")

app = FastAPI(title="Feature Store & Skew Validator", version="0.1.0")
PUBLIC_HTML = Path(__file__).resolve().parent.parent / "public" / "index.html"

class EventInput(BaseModel):
    entity_id: str = "user_101"
    event_timestamp: int = 1734260000
    amount: Optional[float] = 49.5
    category: str = "checkout"
    rolling_sum: Optional[float] = 149.5

class SkewCheckInput(BaseModel):
    offline_values: List[float] = [10.0, 25.5, 49.5]
    online_values: List[float] = [10.0, 25.5, 49.5]
    abs_tolerance: float = 1e-6
    rel_tolerance: float = 1e-5

def _bucket(val: str, buckets: int = 1024) -> int:
    h = 2166136261
    for ch in val.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return int(h % max(1, buckets))

@app.get("/")
def root():
    if PUBLIC_HTML.exists():
        return FileResponse(str(PUBLIC_HTML))
    return JSONResponse({"status": "ok", "service": "feature-store-skew-validator"})

@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "feature-store-skew-validator", "runtime": "vercel-python"}

@app.post("/api/features/compute")
def compute_feature(payload: EventInput) -> Dict[str, Any]:
    amt = float(payload.amount) if payload.amount is not None else 0.0
    roll = float(payload.rolling_sum) if payload.rolling_sum is not None else amt
    return {
        "entity_id": payload.entity_id,
        "event_timestamp": int(payload.event_timestamp),
        "category": payload.category,
        "imputed_amount": amt,
        "rolling_feature_value": roll,
        "category_hash_bucket": _bucket(payload.category),
    }

@app.post("/api/skew/validate")
def validate_skew(payload: SkewCheckInput) -> Dict[str, Any]:
    n = min(len(payload.offline_values), len(payload.online_values))
    if n == 0:
        raise HTTPException(status_code=400, detail="Provide non-empty offline_values and online_values")
    abs_diffs: List[float] = []
    rel_diffs: List[float] = []
    mismatches = 0
    for i in range(n):
        off_v = float(payload.offline_values[i])
        onl_v = float(payload.online_values[i])
        ad = abs(off_v - onl_v)
        rd = ad / max(abs(off_v), abs(onl_v), 1e-12)
        abs_diffs.append(ad)
        rel_diffs.append(rd)
        if not (math.isfinite(ad) and (ad <= payload.abs_tolerance or rd <= payload.rel_tolerance)):
            mismatches += 1
    return {
        "compared_count": n,
        "mismatched_count": mismatches,
        "is_skew_free": mismatches == 0,
        "max_abs_diff": max(abs_diffs),
        "mean_abs_diff": sum(abs_diffs) / n,
        "max_rel_diff": max(rel_diffs),
    }
