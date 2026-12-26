"""
Phase 3A: Live Hyderabad Environmental Telemetry Engine
Fuses:
  1. All live Hyderabad CPCB stations (via WAQI map/bounds)
  2. 36-zone Open-Meteo Weather & Air Quality grid (batched)
  3. Steadman Heat Index (C) & vectorized IDW spatial interpolation
"""

from __future__ import annotations
import os
import time
from typing import Any
import httpx
import numpy as np
from dotenv import load_dotenv
from scipy.spatial import cKDTree

load_dotenv()

GRID_LATS = np.linspace(17.27, 17.58, 6)
GRID_LONS = np.linspace(78.23, 78.62, 6)
ZONE_COORDS = np.array([(lat, lon) for lat in GRID_LATS for lon in GRID_LONS], dtype=np.float64)


def us_aqi_to_pm25(aqi: float) -> float:
    if aqi <= 0:
        return 0.0
    bps = [
        (0, 50, 0.0, 12.0),
        (51, 100, 12.1, 35.4),
        (101, 150, 35.5, 55.4),
        (151, 200, 55.5, 150.4),
        (201, 300, 150.5, 250.4),
        (301, 500, 250.5, 500.4),
    ]
    for a_lo, a_hi, c_lo, c_hi in bps:
        if a_lo <= aqi <= a_hi:
            return c_lo + (aqi - a_lo) * (c_hi - c_lo) / (a_hi - a_lo)
    return 500.4


def compute_heat_index_c(temp_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    tf = temp_c * 9.0 / 5.0 + 32.0
    hi_f = (
        -42.379 + 2.04901523 * tf + 10.14333127 * rh
        - 0.22475541 * tf * rh - 0.00683783 * tf * tf
        - 0.05481717 * rh * rh + 0.00122874 * tf * tf * rh
        + 0.00085282 * tf * rh * rh - 0.00000199 * tf * tf * rh * rh
    )
    hi_c = np.where(tf >= 80.0, (hi_f - 32.0) * 5.0 / 9.0, temp_c)
    return np.maximum(hi_c, temp_c).astype(np.float32)


class HyderabadTelemetry:
    def __init__(self, refresh_interval_s: int = 300):
        self.refresh_interval_s = refresh_interval_s
        self.waqi_token = os.getenv("WAQI_TOKEN", "").strip()
        self.last_updated: float = 0.0
        self.cpcb_stations: list[dict[str, Any]] = []
        self.zone_data: dict[str, np.ndarray] = {}
        self.zone_tree = cKDTree(ZONE_COORDS)
        self._init_defaults()

    def _init_defaults(self) -> None:
        n = len(ZONE_COORDS)
        self.zone_data = {
            "pm25": np.full(n, 48.0, dtype=np.float32),
            "us_aqi": np.full(n, 130.0, dtype=np.float32),
            "temp_c": np.full(n, 31.0, dtype=np.float32),
            "humidity": np.full(n, 55.0, dtype=np.float32),
            "heat_index_c": np.full(n, 33.5, dtype=np.float32),
            "wind_speed": np.full(n, 9.0, dtype=np.float32),
            "wind_dir": np.full(n, 270.0, dtype=np.float32),
            "radiation": np.full(n, 450.0, dtype=np.float32),
            "rain_mm": np.zeros(n, dtype=np.float32),
        }

    def _fetch_open_meteo(self) -> None:
        lat_str = ",".join(f"{c[0]:.4f}" for c in ZONE_COORDS)
        lon_str = ",".join(f"{c[1]:.4f}" for c in ZONE_COORDS)
        weather_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat_str}&longitude={lon_str}"
            "&current=temperature_2m,relative_humidity_2m,precipitation,rain,"
            "wind_speed_10m,wind_direction_10m,shortwave_radiation&timezone=Asia%2FKolkata"
        )
        aq_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat_str}&longitude={lon_str}"
            "&current=pm2_5,us_aqi&timezone=Asia%2FKolkata"
        )
        with httpx.Client(timeout=20.0) as client:
            w_list = client.get(weather_url).raise_for_status().json()
            a_list = client.get(aq_url).raise_for_status().json()
        if isinstance(w_list, dict):
            w_list = [w_list]
        if isinstance(a_list, dict):
            a_list = [a_list]

        temp_c = np.array([float(x["current"].get("temperature_2m", 31.0)) for x in w_list], dtype=np.float32)
        hum = np.array([float(x["current"].get("relative_humidity_2m", 55.0)) for x in w_list], dtype=np.float32)
        rain = np.array([
            max(float(x["current"].get("rain", 0.0) or 0.0), float(x["current"].get("precipitation", 0.0) or 0.0))
            for x in w_list
        ], dtype=np.float32)
        ws = np.array([float(x["current"].get("wind_speed_10m", 8.0)) for x in w_list], dtype=np.float32)
        wd = np.array([float(x["current"].get("wind_direction_10m", 270.0)) for x in w_list], dtype=np.float32)
        rad = np.array([float(x["current"].get("shortwave_radiation", 300.0) or 0.0) for x in w_list], dtype=np.float32)
        pm25 = np.array([float(x["current"].get("pm2_5", 45.0) or 45.0) for x in a_list], dtype=np.float32)
        aqi = np.array([float(x["current"].get("us_aqi", 120.0) or 120.0) for x in a_list], dtype=np.float32)

        self.zone_data = {
            "pm25": pm25, "us_aqi": aqi, "temp_c": temp_c, "humidity": hum,
            "heat_index_c": compute_heat_index_c(temp_c, hum),
            "wind_speed": ws, "wind_dir": wd, "radiation": rad, "rain_mm": rain,
        }

    def _fetch_cpcb_waqi(self) -> None:
        if not self.waqi_token:
            return
        url = f"https://api.waqi.info/map/bounds/?latlng=17.25,78.20,17.60,78.65&token={self.waqi_token}"
        with httpx.Client(timeout=15.0) as client:
            payload = client.get(url).raise_for_status().json()
        if payload.get("status") != "ok":
            return
        stations = []
        for item in payload.get("data", []):
            raw_aqi = str(item.get("aqi", "-")).strip()
            if not raw_aqi.isdigit():
                continue
            aqi_val = float(raw_aqi)
            stations.append({
                "name": item.get("station", {}).get("name", "CPCB Station"),
                "lat": float(item["lat"]), "lon": float(item["lon"]),
                "us_aqi": aqi_val, "pm25": round(us_aqi_to_pm25(aqi_val), 2),
            })
        self.cpcb_stations = stations

    def _fuse_cpcb_into_zones(self) -> None:
        if not self.cpcb_stations:
            return
        st_coords = np.array([[s["lat"], s["lon"]] for s in self.cpcb_stations], dtype=np.float64)
        st_pm = np.array([s["pm25"] for s in self.cpcb_stations], dtype=np.float32)
        fused_pm = self.zone_data["pm25"].copy()
        for i, (zlat, zlon) in enumerate(ZONE_COORDS):
            dist_km = np.hypot((st_coords[:, 0] - zlat) * 111.32, (st_coords[:, 1] - zlon) * 106.2)
            weights = np.exp(-0.5 * (dist_km / 8.0) ** 2)
            w_sum = float(weights.sum())
            if w_sum > 0.05:
                cpcb_est = float(np.dot(weights, st_pm) / w_sum)
                alpha = min(0.75, w_sum / (w_sum + 0.5))
                fused_pm[i] = (1.0 - alpha) * fused_pm[i] + alpha * cpcb_est
        self.zone_data["pm25"] = fused_pm.astype(np.float32)

    def refresh(self, force: bool = False) -> bool:
        now = time.time()
        if not force and (now - self.last_updated) < self.refresh_interval_s:
            return False
        try:
            self._fetch_open_meteo()
        except Exception as exc:
            print(f"[Telemetry] Open-Meteo warning: {exc}")
        try:
            self._fetch_cpcb_waqi()
            self._fuse_cpcb_into_zones()
        except Exception as exc:
            print(f"[Telemetry] CPCB/WAQI warning: {exc}")
        self.last_updated = now
        return True

    def interpolate_for_points(self, lats: np.ndarray, lons: np.ndarray) -> dict[str, np.ndarray]:
        pts = np.column_stack((lats, lons))
        dists, idxs = self.zone_tree.query(pts, k=3)
        weights = 1.0 / (dists + 1e-4)
        weights /= weights.sum(axis=1, keepdims=True)
        return {k: np.sum(arr[idxs] * weights, axis=1).astype(np.float32) for k, arr in self.zone_data.items()}

    def get_live_layers_payload(self) -> dict[str, Any]:
        zones = [
            {
                "lat": round(float(lat), 4), "lon": round(float(lon), 4),
                "pm25": round(float(self.zone_data["pm25"][i]), 1),
                "temp_c": round(float(self.zone_data["temp_c"][i]), 1),
                "heat_index_c": round(float(self.zone_data["heat_index_c"][i]), 1),
                "rain_mm": round(float(self.zone_data["rain_mm"][i]), 2),
                "wind_speed": round(float(self.zone_data["wind_speed"][i]), 1),
            }
            for i, (lat, lon) in enumerate(ZONE_COORDS)
        ]
        return {
            "updated_at": self.last_updated,
            "cpcb_station_count": len(self.cpcb_stations),
            "cpcb_stations": self.cpcb_stations,
            "zones": zones,
        }


if __name__ == "__main__":
    tel = HyderabadTelemetry()
    tel.refresh(force=True)
    print(f"Live CPCB stations fetched: {len(tel.cpcb_stations)}")
    for st in tel.cpcb_stations[:5]:
        print(f"  - {st['name']}: AQI={st['us_aqi']} (PM2.5={st['pm25']} ug/m3)")
    print(f"36-Zone Mean PM2.5: {tel.zone_data['pm25'].mean():.1f} ug/m3")
    print(f"36-Zone Mean Temp:  {tel.zone_data['temp_c'].mean():.1f} C (Heat Index: {tel.zone_data['heat_index_c'].mean():.1f} C)")
    print(f"36-Zone Max Rain:   {tel.zone_data['rain_mm'].max():.2f} mm")
