"""
Phase 2: Greater Hyderabad Urban Micro-Climate Road Graph Builder
Outputs:
  - backend/data/hyderabad_nodes.parquet
  - backend/data/hyderabad_edges.parquet
"""

from pathlib import Path
import math
import time
import numpy as np
import pandas as pd
import osmnx as ox
from scipy.spatial import cKDTree

# Greater Hyderabad Bounding Box: (left/min_lon, bottom/min_lat, right/max_lon, top/max_lat)
BBOX = (78.20, 17.25, 78.65, 17.60)
CENTER_LAT = 17.425
CENTER_LON = 78.425
METERS_PER_DEG_LAT = 111_320.0
METERS_PER_DEG_LON = 111_320.0 * math.cos(math.radians(CENTER_LAT))

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HYD_INDUSTRIAL_ANCHORS = np.array([
    [17.4680, 78.4480],  # Balanagar Industrial Estate
    [17.5300, 78.3600],  # Bollaram IDA
    [17.5320, 78.2640],  # Patancheru / Pashamylaram
    [17.4340, 78.5540],  # Nacharam / Mallapur IDA
    [17.4840, 78.4310],  # Jeedimetla IDA
    [17.4560, 78.4420],  # Sanathnagar Industrial Estate
    [17.4020, 78.5600],  # Uppal IDA
], dtype=np.float64)

ROAD_EMISSION_MAP = {
    "motorway": 1.65, "motorway_link": 1.50,
    "trunk": 1.55, "trunk_link": 1.40,
    "primary": 1.35, "primary_link": 1.25,
    "secondary": 1.15, "secondary_link": 1.05,
    "tertiary": 0.95, "tertiary_link": 0.90,
    "unclassified": 0.80,
    "residential": 0.70,
    "living_street": 0.60,
    "service": 0.75,
}

DEFAULT_SPEED_KPH = {
    "motorway": 65.0, "motorway_link": 45.0,
    "trunk": 50.0, "trunk_link": 35.0,
    "primary": 40.0, "primary_link": 30.0,
    "secondary": 32.0, "secondary_link": 25.0,
    "tertiary": 26.0, "tertiary_link": 22.0,
    "unclassified": 22.0,
    "residential": 18.0,
    "living_street": 15.0,
    "service": 15.0,
}


def latlon_to_xy_meters(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Fast local equirectangular projection (~0.2% accuracy across Hyderabad)."""
    y = (lats - CENTER_LAT) * METERS_PER_DEG_LAT
    x = (lons - CENTER_LON) * METERS_PER_DEG_LON
    return np.column_stack((x, y))


def clean_str_attr(val, default: str = "") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    if isinstance(val, list):
        val = val[0] if val else default
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return default
    return s


def compute_bearing_deg(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorized compass bearing (0-360 deg) from point 1 -> point 2."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(lon2 - lon1)
    y = np.sin(dlon) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlon)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def fetch_feature_centroids(tags: dict, label: str) -> np.ndarray:
    """Download OSM features for BBOX and return (N, 2) array of [lat, lon] centroids."""
    print(f"[2/4] Fetching OSM {label}...")
    try:
        gdf = ox.features_from_bbox(bbox=BBOX, tags=tags)
        if gdf.empty:
            return np.empty((0, 2), dtype=np.float64)
        geom = gdf.geometry.to_crs(epsg=32644).centroid.to_crs(epsg=4326)
        coords = np.column_stack((geom.y.to_numpy(), geom.x.to_numpy()))
        coords = coords[~np.isnan(coords).any(axis=1)]
        print(f"      Found {len(coords):,} {label} features.")
        return coords
    except Exception as exc:
        print(f"      Warning: could not fetch {label} ({exc}). Using fallback.")
        return np.empty((0, 2), dtype=np.float64)


def main():
    t0 = time.time()
    ox.settings.use_cache = True
    ox.settings.log_console = False
    ox.settings.requests_timeout = 300

    print(f"[1/4] Downloading Greater Hyderabad road network for BBOX={BBOX}...")
    G = ox.graph_from_bbox(
        bbox=BBOX,
        network_type="drive",
        simplify=True,
        retain_all=False,
    )
    G = ox.truncate.largest_component(G, strongly=True)
    print(f"      Strongly connected graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges.")

    green_coords = fetch_feature_centroids(
        tags={
            "leisure": ["park", "garden", "nature_reserve"],
            "landuse": ["forest", "grass", "meadow"],
            "natural": ["water", "wood"],
        },
        label="green/water cooling spaces",
    )
    ind_coords = fetch_feature_centroids(
        tags={"landuse": "industrial"},
        label="industrial zones",
    )
    ind_coords = (
        np.vstack([ind_coords, HYD_INDUSTRIAL_ANCHORS])
        if len(ind_coords) > 0
        else HYD_INDUSTRIAL_ANCHORS
    )

    print("[3/4] Indexing nodes & computing vectorized micro-climate edge features...")
    nodes_gdf, edges_gdf = ox.graph_to_gdfs(G, nodes=True, edges=True, fill_edge_geometry=True)
    nodes_gdf = nodes_gdf.reset_index()
    edges_gdf = edges_gdf.reset_index()

    nodes_df = pd.DataFrame({
        "node_idx": np.arange(len(nodes_gdf), dtype=np.int32),
        "osmid": nodes_gdf["osmid"].astype(np.int64),
        "lat": nodes_gdf["y"].astype(np.float32),
        "lon": nodes_gdf["x"].astype(np.float32),
    })
    osmid_to_idx = dict(zip(nodes_df["osmid"].to_numpy(), nodes_df["node_idx"].to_numpy()))

    edges_gdf["u_idx"] = edges_gdf["u"].map(osmid_to_idx).astype(np.int32)
    edges_gdf["v_idx"] = edges_gdf["v"].map(osmid_to_idx).astype(np.int32)
    edges_gdf["length"] = edges_gdf["length"].fillna(20.0).clip(lower=1.0).astype(np.float32)

    edges_gdf = edges_gdf[edges_gdf["u_idx"] != edges_gdf["v_idx"]]
    edges_gdf = (
        edges_gdf.sort_values("length", ascending=True)
        .drop_duplicates(subset=["u_idx", "v_idx"], keep="first")
        .reset_index(drop=True)
    )

    u_idx = edges_gdf["u_idx"].to_numpy()
    v_idx = edges_gdf["v_idx"].to_numpy()
    length_m = edges_gdf["length"].to_numpy()

    node_lat = nodes_df["lat"].to_numpy()
    node_lon = nodes_df["lon"].to_numpy()
    u_lat, u_lon = node_lat[u_idx], node_lon[u_idx]
    v_lat, v_lon = node_lat[v_idx], node_lon[v_idx]
    mid_lat = ((u_lat + v_lat) * 0.5).astype(np.float32)
    mid_lon = ((u_lon + v_lon) * 0.5).astype(np.float32)

    highway_col = edges_gdf["highway"] if "highway" in edges_gdf.columns else ["residential"] * len(edges_gdf)
    name_col = edges_gdf["name"] if "name" in edges_gdf.columns else [""] * len(edges_gdf)

    highway_clean = [clean_str_attr(h, "residential") for h in highway_col]
    name_clean = [clean_str_attr(n, "") for n in name_col]

    speed_kph = np.array([DEFAULT_SPEED_KPH.get(h, 22.0) for h in highway_clean], dtype=np.float32)
    base_time_s = (length_m / (speed_kph * (1000.0 / 3600.0))).astype(np.float32)
    road_emission_factor = np.array([ROAD_EMISSION_MAP.get(h, 0.85) for h in highway_clean], dtype=np.float32)
    bearing = compute_bearing_deg(u_lat, u_lon, v_lat, v_lon).astype(np.float32)

    edge_xy = latlon_to_xy_meters(mid_lat, mid_lon)

    if len(green_coords) > 0:
        green_tree = cKDTree(latlon_to_xy_meters(green_coords[:, 0], green_coords[:, 1]))
        dist_green_m, _ = green_tree.query(edge_xy, k=1)
        dist_green_m = dist_green_m.astype(np.float32)
    else:
        dist_green_m = np.full(len(edges_gdf), 2000.0, dtype=np.float32)

    green_cooling_factor = np.exp(-dist_green_m / 350.0).astype(np.float32)

    ind_tree = cKDTree(latlon_to_xy_meters(ind_coords[:, 0], ind_coords[:, 1]))
    dist_ind_m, ind_nearest_idx = ind_tree.query(edge_xy, k=1)
    dist_ind_m = dist_ind_m.astype(np.float32)
    nearest_ind = ind_coords[ind_nearest_idx]
    ind_bearing = compute_bearing_deg(nearest_ind[:, 0], nearest_ind[:, 1], mid_lat, mid_lon).astype(np.float32)

    edges_df = pd.DataFrame({
        "u_idx": u_idx,
        "v_idx": v_idx,
        "name": name_clean,
        "highway": highway_clean,
        "length_m": length_m,
        "speed_kph": speed_kph,
        "base_time_s": base_time_s,
        "bearing": bearing,
        "mid_lat": mid_lat,
        "mid_lon": mid_lon,
        "dist_green_m": dist_green_m,
        "green_cooling_factor": green_cooling_factor,
        "dist_ind_m": dist_ind_m,
        "ind_bearing": ind_bearing,
        "road_emission_factor": road_emission_factor,
        "geom_wkb": [g.wkb if g is not None else b"" for g in edges_gdf["geometry"]],
        "geom_wkb": [g.wkb if g is not None else b"" for g in edges_gdf["geometry"]],
    })

    print("[4/4] Saving Parquet artifacts...")
    nodes_path = DATA_DIR / "hyderabad_nodes.parquet"
    edges_path = DATA_DIR / "hyderabad_edges.parquet"
    nodes_df.to_parquet(nodes_path, index=False)
    edges_df.to_parquet(edges_path, index=False)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s!")
    print(f"  Nodes saved: {len(nodes_df):,} -> {nodes_path}")
    print(f"  Edges saved: {len(edges_df):,} -> {edges_path}")


if __name__ == "__main__":
    main()
