"""Real-time inference feature serving using the same Rust transformation kernels."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from feature_store.config import FeatureStoreConfig, load_config
from feature_store.online_store import OnlineFeatureStore, create_online_store
from feature_store.transformations import FeatureTransformer


class LiveEventPayload(BaseModel):
    entity_id: str
    event_timestamp: int
    amount: Optional[float] = None
    category: str = "unknown"


class HealthResponse(BaseModel):
    status: str


class FeatureVectorResponse(BaseModel):
    entity_id: str
    event_timestamp: int
    category: str
    imputed_amount: float
    rolling_feature_value: float
    category_hash_bucket: int


class FeatureServingService:
    """Computes or serves online features with zero training-serving skew."""

    def __init__(
        self,
        config: Optional[FeatureStoreConfig] = None,
        transformer: Optional[FeatureTransformer] = None,
        online_store: Optional[OnlineFeatureStore] = None,
    ) -> None:
        self.config = config or load_config()
        self.transformer = transformer or FeatureTransformer(self.config)
        self.online_store = online_store or create_online_store(self.config)
        self._entity_history: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def ingest_and_serve(self, event: Dict[str, Any], persist: bool = True) -> Dict[str, Any]:
        """Transforms a live event against entity history via Rust kernels and optionally persists."""
        entity_id = str(event[self.config.entity_key])
        history = self._entity_history[entity_id]
        feature_row = self.transformer.transform_single_with_history(event, history)

        agg_col = f"rolling_{self.config.transformations.rolling_agg}_amount"
        feature_row["rolling_feature_value"] = float(feature_row[agg_col])

        raw_snapshot = dict(event)
        raw_snapshot[self.config.entity_key] = entity_id
        raw_snapshot[self.config.timestamp_key] = int(event[self.config.timestamp_key])
        raw_snapshot["amount"] = feature_row["imputed_amount"]
        history.append(raw_snapshot)

        if persist:
            self.online_store.upsert_features([feature_row])

        return feature_row

    def get_online_features(
        self,
        entity_id: str,
        event_timestamp: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Fetches pre-materialized features directly from SQLite/PostgreSQL online store."""
        return self.online_store.get_feature_vector(entity_id, event_timestamp=event_timestamp)


def create_fastapi_app(service: Optional[FeatureServingService] = None):
    """Creates an optional FastAPI app if `fastapi` is installed."""
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "FastAPI is not installed. Install with `pip install 'feature-store-skew-validator[api]'`."
        ) from exc

    svc = service or FeatureServingService()
    app = FastAPI(title="Feature Store Serving API", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post("/v1/features/compute", response_model=FeatureVectorResponse)
    def compute_features(payload: LiveEventPayload) -> FeatureVectorResponse:
        row = svc.ingest_and_serve(payload.model_dump(), persist=True)
        return FeatureVectorResponse(
            entity_id=str(row["entity_id"]),
            event_timestamp=int(row["event_timestamp"]),
            category=str(row["category"]),
            imputed_amount=float(row["imputed_amount"]),
            rolling_feature_value=float(row["rolling_feature_value"]),
            category_hash_bucket=int(row["category_hash_bucket"]),
        )

    @app.get("/v1/features/{entity_id}", response_model=FeatureVectorResponse)
    def read_features(entity_id: str, event_timestamp: Optional[int] = None) -> FeatureVectorResponse:
        feat = svc.get_online_features(entity_id, event_timestamp=event_timestamp)
        if feat is None:
            raise HTTPException(status_code=404, detail="Feature vector not found")
        return FeatureVectorResponse(
            entity_id=str(feat["entity_id"]),
            event_timestamp=int(feat["event_timestamp"]),
            category=str(feat["category"]),
            imputed_amount=float(feat["imputed_amount"]),
            rolling_feature_value=float(feat["rolling_feature_value"]),
            category_hash_bucket=int(feat["category_hash_bucket"]),
        )

    return app