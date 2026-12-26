"""
Phase 3B: Spatial XGBoost Micro-Climate Downscaling Models
Trains:
  - backend/data/pm25_model.json (street-level PM2.5 ug/m3)
  - backend/data/heat_model.json (street-level Heat Index C)
  - backend/data/model_metrics.json (Spatial 5-Fold CV metrics)
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EDGES_PATH = DATA_DIR / "hyderabad_edges.parquet"

FEATURE_COLS = [
    "bg_pm25",
    "bg_temp_c",
    "bg_humidity",
    "bg_heat_index_c",
    "wind_speed",
    "radiation",
    "rain_mm",
    "road_emission_factor",
    "green_cooling_factor",
    "dist_ind_km",
    "plume_alignment",
    "traffic_congestion",
    "hour_sin",
    "hour_cos",
]


def compute_plume_alignment(wind_dir_from: np.ndarray, ind_bearing: np.ndarray, dist_ind_m: np.ndarray) -> np.ndarray:
    """Downwind alignment [0, 1] from nearest industrial estate to road segment."""
    wind_dir_to = (wind_dir_from + 180.0) % 360.0
    angle_diff = np.radians(wind_dir_to - ind_bearing)
    alignment = np.maximum(0.0, np.cos(angle_diff))
    decay = np.exp(-dist_ind_m / 3500.0)
    return (alignment * decay).astype(np.float32)


def generate_training_dataset(edges: pd.DataFrame, n_samples: int = 45000, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sample = edges.sample(n=min(n_samples, len(edges)), random_state=seed).reset_index(drop=True)
    n = len(sample)

    # Spatial block IDs (5x5 geographic grid) for leak-free Spatial K-Fold CV
    lat_bin = pd.qcut(sample["mid_lat"], q=5, labels=False, duplicates="drop").to_numpy()
    lon_bin = pd.qcut(sample["mid_lon"], q=5, labels=False, duplicates="drop").to_numpy()
    spatial_groups = (lat_bin * 5 + lon_bin).astype(np.int32)

    # Diverse Hyderabad meteorological & traffic regimes (winter, summer, monsoon, rush hour)
    hour = rng.uniform(0.0, 24.0, n).astype(np.float32)
    bg_pm25 = rng.uniform(18.0, 145.0, n).astype(np.float32)
    bg_temp_c = rng.uniform(16.0, 43.0, n).astype(np.float32)
    bg_humidity = rng.uniform(20.0, 90.0, n).astype(np.float32)
    bg_heat_index_c = (bg_temp_c + np.maximum(0.0, (bg_temp_c - 26.0) * (bg_humidity / 100.0) * 0.45)).astype(np.float32)
    wind_speed = rng.uniform(1.0, 25.0, n).astype(np.float32)
    wind_dir = rng.uniform(0.0, 360.0, n).astype(np.float32)
    daylight = np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 12.0))
    radiation = (daylight * rng.uniform(250.0, 950.0, n)).astype(np.float32)
    rain_mm = np.where(rng.random(n) < 0.15, rng.exponential(3.5, n), 0.0).astype(np.float32)
    traffic_congestion = rng.uniform(1.0, 3.2, n).astype(np.float32)

    road_em = sample["road_emission_factor"].to_numpy(dtype=np.float32)
    green_cool = sample["green_cooling_factor"].to_numpy(dtype=np.float32)
    dist_ind_m = sample["dist_ind_m"].to_numpy(dtype=np.float32)
    ind_bearing = sample["ind_bearing"].to_numpy(dtype=np.float32)
    plume = compute_plume_alignment(wind_dir, ind_bearing, dist_ind_m)

    # Physics-informed street-level PM2.5 target
    canyon_trap = 1.0 + 0.55 * np.exp(-wind_speed / 6.0)
    tailpipe_add = 14.0 * road_em * (traffic_congestion ** 1.15) * canyon_trap
    plume_add = 28.0 * plume * (1.0 + 0.3 * np.exp(-wind_speed / 10.0))
    canopy_filter = 1.0 - 0.14 * green_cool
    rain_washout = np.exp(-rain_mm / 8.0)
    y_pm25 = (bg_pm25 + tailpipe_add + plume_add) * canopy_filter * rain_washout
    y_pm25 = np.clip(y_pm25 + rng.normal(0.0, 2.2, n), 5.0, 450.0).astype(np.float32)

    # Physics-informed street-level Heat Index target
    asphalt_uhi = 0.0038 * radiation * (0.65 + 0.35 * road_em) * (1.0 - 0.55 * green_cool)
    park_cool = 2.6 * green_cool * (0.4 + 0.6 * (radiation / 900.0))
    wind_cool = 0.06 * np.minimum(wind_speed, 20.0)
    rain_cool = 1.8 * (1.0 - np.exp(-rain_mm / 3.0))
    y_heat = bg_heat_index_c + asphalt_uhi - park_cool - wind_cool - rain_cool
    y_heat = np.clip(y_heat + rng.normal(0.0, 0.35, n), 12.0, 56.0).astype(np.float32)

    X = pd.DataFrame({
        "bg_pm25": bg_pm25,
        "bg_temp_c": bg_temp_c,
        "bg_humidity": bg_humidity,
        "bg_heat_index_c": bg_heat_index_c,
        "wind_speed": wind_speed,
        "radiation": radiation,
        "rain_mm": rain_mm,
        "road_emission_factor": road_em,
        "green_cooling_factor": green_cool,
        "dist_ind_km": (dist_ind_m / 1000.0).astype(np.float32),
        "plume_alignment": plume,
        "traffic_congestion": traffic_congestion,
        "hour_sin": np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32),
        "hour_cos": np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32),
    })
    return X, y_pm25, y_heat, spatial_groups


def train_and_evaluate(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, name: str) -> tuple[xgb.XGBRegressor, dict]:
    gkf = GroupKFold(n_splits=5)
    rmses, maes, r2s = [], [], []
    params = dict(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )

    for tr_idx, va_idx in gkf.split(X, y, groups):
        model = xgb.XGBRegressor(**params)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        preds = model.predict(X.iloc[va_idx])
        rmses.append(float(np.sqrt(mean_squared_error(y[va_idx], preds))))
        maes.append(float(mean_absolute_error(y[va_idx], preds)))
        r2s.append(float(r2_score(y[va_idx], preds)))

    final_model = xgb.XGBRegressor(**params)
    final_model.fit(X, y)

    importances = {
        col: round(float(imp), 4)
        for col, imp in sorted(zip(FEATURE_COLS, final_model.feature_importances_), key=lambda kv: -kv[1])
    }
    metrics = {
        "model": name,
        "cv_strategy": "Spatial 5-Fold GroupKFold (5x5 Hyderabad blocks)",
        "rmse_mean": round(float(np.mean(rmses)), 4),
        "mae_mean": round(float(np.mean(maes)), 4),
        "r2_mean": round(float(np.mean(r2s)), 4),
        "top_features": dict(list(importances.items())[:6]),
    }
    print(f"[{name}] Spatial 5-Fold CV -> RMSE: {metrics['rmse_mean']:.3f} | MAE: {metrics['mae_mean']:.3f} | R2: {metrics['r2_mean']:.4f}")
    return final_model, metrics


def main():
    t0 = time.time()
    print(f"Loading graph edges from {EDGES_PATH}...")
    edges = pd.read_parquet(
        EDGES_PATH,
        columns=["mid_lat", "mid_lon", "road_emission_factor", "green_cooling_factor", "dist_ind_m", "ind_bearing"],
    )
    print(f"Loaded {len(edges):,} edges. Generating 45,000 spatially blocked training samples...")
    X, y_pm25, y_heat, groups = generate_training_dataset(edges, n_samples=45000)

    pm_model, pm_metrics = train_and_evaluate(X, y_pm25, groups, "PM2.5 Downscaler")
    heat_model, heat_metrics = train_and_evaluate(X, y_heat, groups, "Heat Index Downscaler")

    pm_model.save_model(DATA_DIR / "pm25_model.json")
    heat_model.save_model(DATA_DIR / "heat_model.json")
    with open(DATA_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"pm25": pm_metrics, "heat": heat_metrics, "features": FEATURE_COLS}, f, indent=2)

    print(f"\nSaved models & metrics to {DATA_DIR} in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
