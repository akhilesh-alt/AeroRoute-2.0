"""
Phase 4 (Upgraded): Physiology-Aware Multi-Objective Pareto A* Routing Engine
Location: backend/app/routing_engine.py
"""

from __future__ import annotations
import heapq
import math
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv
from scipy.spatial import cKDTree
from shapely import wkb

from backend.app.realtime_feeds import HyderabadTelemetry

load_dotenv()

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CENTER_LAT = 17.425
METERS_PER_DEG_LAT = 111_320.0
METERS_PER_DEG_LON = 111_320.0 * math.cos(math.radians(CENTER_LAT))

PROFILES: dict[str, dict[str, float]] = {
    "two_wheeler": {"ve_lpm": 18.0, "filtration": 0.05, "speed_mult": 1.05, "heat_sens": 1.25},
    "standard_car": {"ve_lpm": 10.0, "filtration": 0.45, "speed_mult": 1.00, "heat_sens": 0.60},
    "cyclist": {"ve_lpm": 38.0, "filtration": 0.00, "speed_mult": 0.55, "heat_sens": 1.40},
    "pedestrian": {"ve_lpm": 22.0, "filtration": 0.00, "speed_mult": 0.20, "heat_sens": 1.35},
    "asthma_sensitive": {"ve_lpm": 20.0, "filtration": 0.05, "speed_mult": 1.00, "heat_sens": 1.30},
}

HAZARD_PENALTIES: dict[str, dict[str, float]] = {
    "construction_dust": {"pm_boost": 140.0, "time_mult": 1.25, "radius_m": 600.0},
    "open_burning": {"pm_boost": 180.0, "time_mult": 1.15, "radius_m": 600.0},
    "traffic_jam": {"pm_boost": 45.0, "time_mult": 2.40, "radius_m": 550.0},
    "road_closure": {"pm_boost": 150.0, "time_mult": 8.00, "radius_m": 400.0},
}


def compute_plume_alignment(wind_dir_from: np.ndarray, ind_bearing: np.ndarray, dist_ind_m: np.ndarray) -> np.ndarray:
    wind_dir_to = (wind_dir_from + 180.0) % 360.0
    angle_diff = np.radians(wind_dir_to - ind_bearing)
    alignment = np.maximum(0.0, np.cos(angle_diff))
    decay = np.exp(-dist_ind_m / 3500.0)
    return (alignment * decay).astype(np.float32)


class AeroRouteEngine:
    def __init__(self, start_bg_thread: bool = True) -> None:
        t0 = time.time()
        self.tomtom_key = os.getenv("TOMTOM_API_KEY", "").strip()
        self.telemetry = HyderabadTelemetry(refresh_interval_s=300)

        print("[Engine] Loading Hyderabad graph & XGBoost models...")
        nodes_df = pd.read_parquet(DATA_DIR / "hyderabad_nodes.parquet")
        edges_df = pd.read_parquet(DATA_DIR / "hyderabad_edges.parquet")

        self.node_lat = nodes_df["lat"].to_numpy(dtype=np.float32)
        self.node_lon = nodes_df["lon"].to_numpy(dtype=np.float32)
        self.n_nodes = len(self.node_lat)
        self.node_tree = cKDTree(np.column_stack((self.node_lat, self.node_lon)))

        edges_df = edges_df.sort_values("u_idx", kind="mergesort").reset_index(drop=True)
        self.u_idx = edges_df["u_idx"].to_numpy(dtype=np.int32)
        self.v_idx = edges_df["v_idx"].to_numpy(dtype=np.int32)
        self.n_edges = len(self.u_idx)

        counts = np.bincount(self.u_idx, minlength=self.n_nodes)
        self.indptr = np.zeros(self.n_nodes + 1, dtype=np.int32)
        np.cumsum(counts, out=self.indptr[1:])

        self.edge_name = edges_df["name"].astype(str).to_numpy()
        self.edge_highway = edges_df["highway"].astype(str).to_numpy()
        self.edge_is_res = pd.Series(self.edge_highway).str.contains("residential|living_street", regex=True).to_numpy()
        self.edge_length_m = edges_df["length_m"].to_numpy(dtype=np.float32)
        self.edge_base_time_s = edges_df["base_time_s"].to_numpy(dtype=np.float32)
        self.edge_mid_lat = edges_df["mid_lat"].to_numpy(dtype=np.float32)
        self.edge_mid_lon = edges_df["mid_lon"].to_numpy(dtype=np.float32)
        self.edge_road_em = edges_df["road_emission_factor"].to_numpy(dtype=np.float32)
        self.edge_green_cool = edges_df["green_cooling_factor"].to_numpy(dtype=np.float32)
        self.edge_dist_ind_m = edges_df["dist_ind_m"].to_numpy(dtype=np.float32)
        self.edge_ind_bearing = edges_df["ind_bearing"].to_numpy(dtype=np.float32)
        self.edge_geom_wkb = edges_df["geom_wkb"].to_numpy() if "geom_wkb" in edges_df.columns else None

        self.pm_model = xgb.XGBRegressor()
        self.pm_model.load_model(DATA_DIR / "pm25_model.json")
        self.heat_model = xgb.XGBRegressor()
        self.heat_model.load_model(DATA_DIR / "heat_model.json")

        self.edge_pm25 = np.full(self.n_edges, 45.0, dtype=np.float32)
        self.edge_heat = np.full(self.n_edges, 32.0, dtype=np.float32)
        self.edge_plume = np.zeros(self.n_edges, dtype=np.float32)

        self.telemetry_epoch = 0
        self.hazard_epoch = 0
        self.hazard_pins: list[dict[str, Any]] = []
        self._traffic_cache: dict[tuple[float, float], tuple[float, float]] = {}
        self._route_cache: dict[tuple, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

        self.refresh_environment(force=True)
        if start_bg_thread:
            threading.Thread(target=self._background_env_worker, daemon=True).start()
        print(f"[Engine] Ready in {time.time() - t0:.2f}s ({self.n_nodes:,} nodes, {self.n_edges:,} edges).")

    def _background_env_worker(self) -> None:
        while True:
            time.sleep(300)
            try:
                self.refresh_environment(force=True)
            except Exception:
                pass

    def refresh_environment(self, force: bool = False) -> None:
        refreshed = self.telemetry.refresh(force=force)
        if not refreshed and self.telemetry_epoch > 0:
            return

        interp = self.telemetry.interpolate_for_points(self.edge_mid_lat, self.edge_mid_lon)
        now = datetime.now()
        hour = now.hour + now.minute / 60.0
        plume = compute_plume_alignment(interp["wind_dir"], self.edge_ind_bearing, self.edge_dist_ind_m)

        rush = 1.0 + 0.65 * math.exp(-((hour - 9.5) / 2.0) ** 2) + 0.75 * math.exp(-((hour - 18.5) / 2.2) ** 2)
        traffic_cong = np.clip(rush * (0.75 + 0.25 * self.edge_road_em), 1.0, 3.0).astype(np.float32)

        X = np.column_stack((
            interp["pm25"],
            interp["temp_c"],
            interp["humidity"],
            interp["heat_index_c"],
            interp["wind_speed"],
            interp["radiation"],
            interp["rain_mm"],
            self.edge_road_em,
            self.edge_green_cool,
            self.edge_dist_ind_m / 1000.0,
            plume,
            traffic_cong,
            np.full(self.n_edges, math.sin(2.0 * math.pi * hour / 24.0), dtype=np.float32),
            np.full(self.n_edges, math.cos(2.0 * math.pi * hour / 24.0), dtype=np.float32),
        ))

        new_pm25 = np.clip(self.pm_model.predict(X), 5.0, 450.0).astype(np.float32)
        new_heat = np.clip(self.heat_model.predict(X), 12.0, 56.0).astype(np.float32)

        with self._lock:
            self.edge_pm25 = new_pm25
            self.edge_heat = new_heat
            self.edge_plume = plume
            self.telemetry_epoch += 1
            self._route_cache.clear()

    def add_hazard_pin(
        self,
        lat: float,
        lon: float,
        hazard_type: str = "construction_dust",
        severity: float = 1.0,
        description: str = "",
    ) -> dict[str, Any]:
        cfg = HAZARD_PENALTIES.get(hazard_type, HAZARD_PENALTIES["construction_dust"])
        pin = {
            "id": f"pin_{int(time.time() * 1000)}",
            "lat": float(lat),
            "lon": float(lon),
            "hazard_type": hazard_type,
            "severity": float(np.clip(severity, 0.2, 2.0)),
            "radius_m": cfg["radius_m"],
            "description": description or f"Reported {hazard_type.replace('_', ' ')}",
            "reported_at": datetime.now().isoformat(),
        }
        d_lat = (self.edge_mid_lat - lat) * METERS_PER_DEG_LAT
        d_lon = (self.edge_mid_lon - lon) * METERS_PER_DEG_LON
        affected = int(np.sum((d_lat * d_lat + d_lon * d_lon) <= (cfg["radius_m"] ** 2)))
        with self._lock:
            self.hazard_pins.append(pin)
            self.hazard_epoch += 1
            self._route_cache.clear()
        return {"pin": pin, "affected_edges": affected}

    def clear_hazard_pins(self) -> int:
        with self._lock:
            n = len(self.hazard_pins)
            self.hazard_pins.clear()
            self.hazard_epoch += 1
            self._route_cache.clear()
        return n

    def _fetch_corridor_traffic_ratio(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        if not self.tomtom_key:
            return 1.0
        mid_lat, mid_lon = (lat1 + lat2) * 0.5, (lon1 + lon2) * 0.5
        cache_key = (round(mid_lat, 2), round(mid_lon, 2))
        now = time.time()
        cached = self._traffic_cache.get(cache_key)
        if cached and (now - cached[0]) < 300.0:
            return cached[1]

        url = (
            "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
            f"?point={mid_lat:.5f},{mid_lon:.5f}&key={self.tomtom_key}"
        )
        ratio = 1.0
        try:
            with httpx.Client(timeout=3.5) as client:
                data = client.get(url).raise_for_status().json().get("flowSegmentData", {})
            curr = float(data.get("currentSpeed", 0) or 0)
            free = float(data.get("freeFlowSpeed", 0) or 0)
            if curr > 1.0 and free > 1.0:
                ratio = float(np.clip(free / curr, 1.0, 2.8))
        except Exception:
            pass
        self._traffic_cache[cache_key] = (now, ratio)
        return ratio

    def snap_candidates(self, lat: float, lon: float, k: int = 6) -> list[int]:
        _, idxs = self.node_tree.query([lat, lon], k=k)
        if np.ndim(idxs) == 0:
            return [int(idxs)]
        return [int(i) for i in idxs]

    def _run_astar(
        self,
        start_node: int,
        end_node: int,
        edge_weights: np.ndarray,
        heuristic_scale: float,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> list[int]:
        target_lat = float(self.node_lat[end_node])
        target_lon = float(self.node_lon[end_node])
        node_lat = self.node_lat
        node_lon = self.node_lon
        indptr = self.indptr
        v_idx = self.v_idx

        use_bbox = bbox is not None
        min_lat, max_lat, min_lon, max_lon = bbox if bbox else (0.0, 0.0, 0.0, 0.0)

        g_score = np.full(self.n_nodes, np.inf, dtype=np.float64)
        parent_node = np.full(self.n_nodes, -1, dtype=np.int32)
        parent_edge = np.full(self.n_nodes, -1, dtype=np.int32)

        g_score[start_node] = 0.0
        heap: list[tuple[float, int]] = [(0.0, start_node)]

        while heap:
            _, u = heapq.heappop(heap)
            if u == end_node:
                break
            g_u = g_score[u]
            start_e, end_e = indptr[u], indptr[u + 1]
            for e in range(start_e, end_e):
                v = int(v_idx[e])
                if use_bbox:
                    v_lat = float(node_lat[v])
                    v_lon = float(node_lon[v])
                    if v_lat < min_lat or v_lat > max_lat or v_lon < min_lon or v_lon > max_lon:
                        continue
                tentative_g = g_u + float(edge_weights[e])
                if tentative_g < g_score[v]:
                    g_score[v] = tentative_g
                    parent_node[v] = u
                    parent_edge[v] = e
                    dy = (float(node_lat[v]) - target_lat) * METERS_PER_DEG_LAT
                    dx = (float(node_lon[v]) - target_lon) * METERS_PER_DEG_LON
                    h = math.hypot(dx, dy) * heuristic_scale
                    heapq.heappush(heap, (tentative_g + h, v))

        if parent_node[end_node] == -1 and start_node != end_node:
            return []

        edges_path: list[int] = []
        curr = end_node
        while curr != start_node:
            e = int(parent_edge[curr])
            if e == -1:
                break
            edges_path.append(e)
            curr = int(parent_node[curr])
        edges_path.reverse()
        return edges_path

    @staticmethod
    def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        y = math.sin(math.radians(lon2 - lon1)) * math.cos(math.radians(lat2))
        x = (
            math.cos(math.radians(lat1)) * math.sin(math.radians(lat2))
            - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(math.radians(lon2 - lon1))
        )
        return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

    def _build_turn_instructions(self, edge_ids: list[int]) -> list[dict[str, Any]]:
        if not edge_ids:
            return []
        steps: list[dict[str, Any]] = []
        prev_bearing: float | None = None
        acc_dist = 0.0
        first_nm = self.edge_name[edge_ids[0]].strip()
        current_street = first_nm if first_nm not in ("", "nan", "None") else "Hyderabad Road"

        for e in edge_ids:
            u, v = int(self.u_idx[e]), int(self.v_idx[e])
            nm = self.edge_name[e].strip()
            st = nm if nm not in ("", "nan", "None") else current_street
            b = self._bearing_deg(
                float(self.node_lat[u]), float(self.node_lon[u]),
                float(self.node_lat[v]), float(self.node_lon[v]),
            )
            if prev_bearing is not None:
                diff = (b - prev_bearing + 540.0) % 360.0 - 180.0
                if abs(diff) >= 38.0 or (st != current_street and acc_dist >= 180.0):
                    action = "Turn right" if diff >= 38.0 else ("Turn left" if diff <= -38.0 else "Continue")
                    steps.append({
                        "instruction": f"{action} onto {st}",
                        "distance_m": round(acc_dist),
                        "lat": round(float(self.node_lat[u]), 6),
                        "lon": round(float(self.node_lon[u]), 6),
                    })
                    acc_dist = 0.0
                    current_street = st
            acc_dist += float(self.edge_length_m[e])
            prev_bearing = b

        last_v = int(self.v_idx[edge_ids[-1]])
        steps.append({
            "instruction": f"Arrive at destination via {current_street}",
            "distance_m": round(acc_dist),
            "lat": round(float(self.node_lat[last_v]), 6),
            "lon": round(float(self.node_lon[last_v]), 6),
        })
        return steps[:18]

    def _forecast_departure_windows(self, base_inhaled_ug: float, base_duration_min: float) -> dict[str, Any]:
        now = datetime.now()
        hour_float = now.hour + now.minute / 60.0
        is_weekend = now.weekday() >= 5
        slots = [("Now", 0.0), ("+30 min", 0.5), ("+1 hr", 1.0), ("+2 hrs", 2.0)]

        def rush_val(h: float) -> float:
            m_pk = math.exp(-0.5 * ((h - 9.5) / 1.5) ** 2)
            e_pk = math.exp(-0.5 * ((h - 18.5) / 1.8) ** 2)
            return (0.75 if is_weekend else 1.0) * (0.35 + 0.65 * max(m_pk, e_pk))

        now_rush = rush_val(hour_float)
        windows: list[dict[str, Any]] = []
        best_slot, min_ug = "Now", float("inf")
        for label, offset in slots:
            r = rush_val((hour_float + offset) % 24.0)
            ratio = 0.65 + 0.35 * (r / max(now_rush, 0.1))
            est_ug = round(base_inhaled_ug * ratio, 2)
            est_min = round(base_duration_min * (0.82 + 0.18 * (r / max(now_rush, 0.1))), 1)
            dep_time = (now + timedelta(hours=offset)).strftime("%I:%M %p")
            if est_ug < min_ug:
                min_ug, best_slot = est_ug, label
            windows.append({
                "slot": label,
                "departure_time": dep_time,
                "est_inhaled_pm25_ug": est_ug,
                "est_duration_min": est_min,
            })
        return {"recommended_slot": best_slot, "windows": windows}

    def _build_route_payload(
        self,
        label: str,
        edge_ids: list[int],
        profile_cfg: dict[str, float],
        edge_time_s: np.ndarray,
        edge_pm25: np.ndarray,
        edge_heat: np.ndarray,
        include_turns: bool = False,
    ) -> dict[str, Any]:
        if not edge_ids:
            return {"label": label, "found": False}

        e_arr = np.array(edge_ids, dtype=np.int32)
        lengths = self.edge_length_m[e_arr]
        dist_m = float(lengths.sum())
        seg_time_s = edge_time_s[e_arr]
        time_s = float(seg_time_s.sum())
        pm_vals = edge_pm25[e_arr]
        heat_vals = edge_heat[e_arr]

        seg_time_min = seg_time_s / 60.0
        inhaled_ug = float(np.sum(pm_vals * (profile_cfg["ve_lpm"] / 1000.0) * seg_time_min * (1.0 - profile_cfg["filtration"])))
        avg_pm25 = float(np.average(pm_vals, weights=lengths))
        avg_heat = float(np.average(heat_vals, weights=lengths))
        green_idx = float(np.average(self.edge_green_cool[e_arr], weights=lengths))
        plume_idx = float(np.average(self.edge_plume[e_arr], weights=lengths))

        cum_km = np.cumsum(lengths) / 1000.0
        n_pts = min(20, len(e_arr))
        sample_idx = np.linspace(0, len(e_arr) - 1, n_pts, dtype=int)
        exposure_profile = [
            {"dist_km": round(float(cum_km[i]), 2), "pm25": round(float(pm_vals[i]), 1), "heat_c": round(float(heat_vals[i]), 1)}
            for i in sample_idx
        ]

        coords: list[list[float]] = []
        for e in edge_ids:
            seg_pts: list[list[float]] = []
            if self.edge_geom_wkb is not None and self.edge_geom_wkb[e]:
                try:
                    geom = wkb.loads(self.edge_geom_wkb[e])
                    seg_pts = [[round(x, 6), round(y, 6)] for x, y in geom.coords]
                except Exception:
                    seg_pts = []
            if not seg_pts:
                u, v = int(self.u_idx[e]), int(self.v_idx[e])
                seg_pts = [
                    [round(float(self.node_lon[u]), 6), round(float(self.node_lat[u]), 6)],
                    [round(float(self.node_lon[v]), 6), round(float(self.node_lat[v]), 6)],
                ]
            if coords and coords[-1] == seg_pts[0]:
                coords.extend(seg_pts[1:])
            else:
                coords.extend(seg_pts)

        streets: list[str] = []
        for e in edge_ids:
            nm = self.edge_name[e].strip()
            if nm and nm not in ("nan", "None") and (not streets or streets[-1] != nm):
                streets.append(nm)

        payload: dict[str, Any] = {
            "label": label,
            "found": True,
            "distance_km": round(dist_m / 1000.0, 2),
            "duration_min": round(time_s / 60.0, 1),
            "avg_pm25": round(avg_pm25, 1),
            "avg_heat_index_c": round(avg_heat, 1),
            "inhaled_pm25_ug": round(inhaled_ug, 2),
            "green_corridor_index": round(green_idx, 3),
            "plume_exposure_index": round(plume_idx, 3),
            "streets": streets[:12],
            "exposure_profile": exposure_profile,
            "geometry": {"type": "LineString", "coordinates": coords},
        }
        if include_turns:
            payload["turn_by_turn"] = self._build_turn_instructions(edge_ids)
        return payload

    def compute_pareto_routes(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        profile: str = "two_wheeler",
        custom_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        profile_cfg = PROFILES.get(profile, PROFILES["two_wheeler"])

        cw_key = (
            round(float(custom_weights.get("w_time", 0.35)), 2),
            round(float(custom_weights.get("w_pm", 0.60)), 2),
            round(float(custom_weights.get("w_heat", 0.05)), 2),
        ) if custom_weights else None

        cache_key = (
            round(origin_lat, 4), round(origin_lon, 4),
            round(dest_lat, 4), round(dest_lon, 4),
            profile, cw_key, self.telemetry_epoch, self.hazard_epoch,
        )
        cached = self._route_cache.get(cache_key)
        if cached and (time.time() - cached[0]) < 180.0:
            res = dict(cached[1])
            res["cache_hit"] = True
            res["compute_ms"] = round((time.time() - t0) * 1000.0, 1)
            return res

        with self._lock:
            base_pm25 = self.edge_pm25
            base_heat = self.edge_heat
            active_pins = list(self.hazard_pins)

        traffic_ratio = self._fetch_corridor_traffic_ratio(origin_lat, origin_lon, dest_lat, dest_lon)
        edge_traffic = 1.0 + (traffic_ratio - 1.0) * (0.35 + 0.65 * self.edge_road_em)
        alley_penalty = np.where(self.edge_is_res, 1.25, 1.0).astype(np.float32) if profile != "pedestrian" else 1.0
        time_cost = (self.edge_base_time_s * edge_traffic * alley_penalty / profile_cfg["speed_mult"]).astype(np.float32)
        pm_vals = (base_pm25 * (1.0 + 0.18 * (edge_traffic - 1.0))).astype(np.float32)

        if active_pins:
            pm_vals = pm_vals.copy()
            time_cost = time_cost.copy()
            for pin in active_pins:
                cfg = HAZARD_PENALTIES.get(pin["hazard_type"], HAZARD_PENALTIES["construction_dust"])
                rad, sev = float(pin["radius_m"]), float(pin["severity"])
                d_m = np.hypot(
                    (self.edge_mid_lat - pin["lat"]) * METERS_PER_DEG_LAT,
                    (self.edge_mid_lon - pin["lon"]) * METERS_PER_DEG_LON,
                )
                mask = d_m <= rad
                if np.any(mask):
                    decay = np.exp(-d_m[mask] / (rad * 0.6))
                    pm_vals[mask] += cfg["pm_boost"] * sev * decay
                    time_cost[mask] *= 1.0 + (cfg["time_mult"] - 1.0) * sev * decay

        pm_balanced = time_cost * np.power(np.clip(pm_vals / 50.0, 0.2, 6.0), 1.8)
        pm_clean = time_cost * np.power(np.clip(pm_vals / 45.0, 0.2, 6.0), 3.0) * (1.0 - 0.25 * self.edge_green_cool)
        heat_cost = time_cost * np.clip((base_heat - 26.0) / 10.0, 0.0, 3.0) * profile_cfg["heat_sens"]

        if cw_key:
            tot = max(sum(cw_key), 1e-6)
            wt, wp, wh = cw_key[0] / tot, cw_key[1] / tot, cw_key[2] / tot
            bal_weights, bal_wt = wt * time_cost + wp * pm_balanced + wh * heat_cost, wt
        else:
            bal_weights, bal_wt = 0.35 * time_cost + 0.60 * pm_balanced + 0.05 * heat_cost, 0.35

        objectives = [
            ("fastest", time_cost, 1.0),
            ("balanced", bal_weights, bal_wt),
            ("aeroroute_zero", 0.10 * time_cost + 0.85 * pm_clean + 0.05 * heat_cost, 0.10),
        ]

        buf = max(0.03, 0.35 * max(abs(origin_lat - dest_lat), abs(origin_lon - dest_lon)))
        bbox = (
            min(origin_lat, dest_lat) - buf, max(origin_lat, dest_lat) + buf,
            min(origin_lon, dest_lon) - buf, max(origin_lon, dest_lon) + buf,
        )

        o_cands = self.snap_candidates(origin_lat, origin_lon, k=6)
        d_cands = self.snap_candidates(dest_lat, dest_lon, k=6)
        start_node, end_node, fast_edges = o_cands[0], d_cands[0], []
        fast_h = (1.0 / (75.0 * 1000.0 / 3600.0)) * 0.85
        for o_n in o_cands:
            for d_n in d_cands:
                fast_edges = self._run_astar(o_n, d_n, time_cost, fast_h, bbox=bbox)
                if not fast_edges:
                    fast_edges = self._run_astar(o_n, d_n, time_cost, fast_h, bbox=None)
                if fast_edges:
                    start_node, end_node = o_n, d_n
                    break
            if fast_edges:
                break

        routes: dict[str, Any] = {}
        for label, weights, w_t in objectives:
            if label == "fastest":
                edge_ids = fast_edges
            else:
                h_scale = (w_t / (75.0 * 1000.0 / 3600.0)) * 0.85
                edge_ids = self._run_astar(start_node, end_node, weights, h_scale, bbox=bbox)
                if not edge_ids:
                    edge_ids = self._run_astar(start_node, end_node, weights, h_scale, bbox=None)
            routes[label] = self._build_route_payload(
                label, edge_ids, profile_cfg, time_cost, pm_vals, base_heat,
                include_turns=(label == "aeroroute_zero"),
            )

        fast_r, zero_r = routes["fastest"], routes["aeroroute_zero"]
        fast_dose, zero_dose = fast_r.get("inhaled_pm25_ug", 0.0), zero_r.get("inhaled_pm25_ug", 0.0)
        pm_saved_ug = round(fast_dose - zero_dose, 2)
        pm_saved_pct = round((pm_saved_ug / fast_dose) * 100.0, 1) if fast_dose > 0 else 0.0
        conc_saved_pct = (
            round(((fast_r["avg_pm25"] - zero_r["avg_pm25"]) / fast_r["avg_pm25"]) * 100.0, 1)
            if fast_r.get("avg_pm25", 0) > 0 else 0.0
        )
        heat_saved_c = round(fast_r.get("avg_heat_index_c", 0.0) - zero_r.get("avg_heat_index_c", 0.0), 2)
        time_diff_min = round(zero_r.get("duration_min", 0.0) - fast_r.get("duration_min", 0.0), 1)
        weekly_cig_saved = round(max(0.0, (pm_saved_ug * 10.0) / 350.0), 2)

        xai_reasons: list[str] = [
            f"Fused {len(self.telemetry.cpcb_stations)} live Hyderabad CPCB stations with 36-zone Open-Meteo weather."
        ]
        if conc_saved_pct > 0:
            xai_reasons.append(f"Reduced ambient PM2.5 exposure by {conc_saved_pct}% ({fast_r['avg_pm25']} -> {zero_r['avg_pm25']} ug/m3).")
        if zero_r.get("green_corridor_index", 0) > fast_r.get("green_corridor_index", 0):
            gain = round((zero_r["green_corridor_index"] - fast_r["green_corridor_index"]) * 100.0, 1)
            xai_reasons.append(f"Prioritized greener lake/park corridors (+{gain}% canopy cooling index).")
        if zero_r.get("plume_exposure_index", 0) < fast_r.get("plume_exposure_index", 0):
            xai_reasons.append("Avoided downwind industrial plumes and high-emission arterial canyons.")
        if active_pins:
            xai_reasons.append(f"Dynamically routed around {len(active_pins)} active commuter hazard pin(s).")

        departure_planner = self._forecast_departure_windows(
            zero_r.get("inhaled_pm25_ug", 0.0), zero_r.get("duration_min", 0.0)
        )

        result = {
            "profile": profile,
            "traffic_congestion_ratio": round(traffic_ratio, 2),
            "compute_ms": round((time.time() - t0) * 1000.0, 1),
            "cache_hit": False,
            "active_hazards": len(active_pins),
            "savings": {
                "pm25_concentration_reduction_pct": conc_saved_pct,
                "inhaled_pm25_saved_ug": pm_saved_ug,
                "inhaled_pm25_saved_pct": pm_saved_pct,
                "thermal_cooling_c": heat_saved_c,
                "time_tradeoff_min": time_diff_min,
                "weekly_cigarette_equiv_avoided": weekly_cig_saved,
            },
            "xai_explanations": xai_reasons,
            "departure_planner": departure_planner,
            "routes": routes,
        }
        self._route_cache[cache_key] = (time.time(), result)
        return result


if __name__ == "__main__":
    engine = AeroRouteEngine(start_bg_thread=False)
    res = engine.compute_pareto_routes(17.5203, 78.3674, 17.4435, 78.3772, profile="two_wheeler")
    print(f"\n[Run 1 - Cold] Computed 3 Pareto routes in {res['compute_ms']} ms (Traffic: {res['traffic_congestion_ratio']}x)")
    for key, r in res["routes"].items():
        print(
            f"  [{key:14s}] {r['distance_km']:5.2f} km | {r['duration_min']:4.1f} min | "
            f"PM2.5: {r['avg_pm25']:4.1f} ug/m3 | Heat: {r['avg_heat_index_c']:4.1f} C | "
            f"Dose: {r['inhaled_pm25_ug']:5.2f} ug | Profile pts: {len(r['exposure_profile'])}"
        )
    print(f"Savings: {res['savings']}")
    print(f"XAI: {res['xai_explanations']}")
    print(f"Best Departure: {res['departure_planner']['recommended_slot']}")

    res2 = engine.compute_pareto_routes(17.5203, 78.3674, 17.4435, 78.3772, profile="two_wheeler")
    print(f"[Run 2 - Cached] Returned in {res2['compute_ms']} ms (cache_hit={res2['cache_hit']})")
