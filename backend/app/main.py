"""
Phase 5: AeroRoute-Zero v2 FastAPI Backend Server
Location: backend/app/main.py
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.app.routing_engine import AeroRouteEngine, HAZARD_PENALTIES, PROFILES

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

app = FastAPI(title="AeroRoute-Zero v2 API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine: AeroRouteEngine | None = None


class CustomWeights(BaseModel):
    w_time: float = Field(default=0.35, ge=0.0, le=1.0)
    w_pm: float = Field(default=0.60, ge=0.0, le=1.0)
    w_heat: float = Field(default=0.05, ge=0.0, le=1.0)


class RouteRequest(BaseModel):
    origin_lat: float = Field(..., ge=17.20, le=17.65)
    origin_lon: float = Field(..., ge=78.15, le=78.70)
    dest_lat: float = Field(..., ge=17.20, le=17.65)
    dest_lon: float = Field(..., ge=78.15, le=78.70)
    profile: str = Field(default="two_wheeler")
    custom_weights: CustomWeights | None = None


class HazardPinRequest(BaseModel):
    lat: float = Field(..., ge=17.20, le=17.65)
    lon: float = Field(..., ge=78.15, le=78.70)
    hazard_type: str = Field(default="construction_dust")
    severity: float = Field(default=1.0, ge=0.2, le=2.0)
    description: str = Field(default="")


@app.on_event("startup")
def startup_event() -> None:
    global engine
    engine = AeroRouteEngine(start_bg_thread=True)

@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "engine_ready": engine is not None,
        "nodes": engine.n_nodes if engine else 0,
        "edges": engine.n_edges if engine else 0,
        "profiles": list(PROFILES.keys()),
        "hazard_types": list(HAZARD_PENALTIES.keys()),
        "active_hazards": len(engine.hazard_pins) if engine else 0,
    }


@app.get("/api/live-layers")
def live_layers() -> dict[str, Any]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine initializing")
    return engine.telemetry.get_live_layers_payload()


@app.get("/api/model-metrics")
def model_metrics() -> dict[str, Any]:
    metrics_path = DATA_DIR / "model_metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Metrics not found")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.get("/api/hazards")
def list_hazards() -> dict[str, Any]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine initializing")
    return {"hazards": engine.hazard_pins}


@app.post("/api/hazards")
def add_hazard(req: HazardPinRequest) -> dict[str, Any]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine initializing")
    return engine.add_hazard_pin(
        req.lat, req.lon, req.hazard_type, req.severity, req.description
    )


@app.delete("/api/hazards")
def clear_hazards() -> dict[str, Any]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine initializing")
    return {"cleared": engine.clear_hazard_pins()}


@app.post("/api/route")
def compute_route(req: RouteRequest) -> dict[str, Any]:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine initializing")
    cw = req.custom_weights.model_dump() if req.custom_weights else None
    return engine.compute_pareto_routes(
        req.origin_lat, req.origin_lon, req.dest_lat, req.dest_lon, req.profile, cw
    )
