"""Building shadows: computation, rasterization, and shade scoring for edges."""

import math
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from pybdshadow.pybdshadow import get_position
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin


def load_buildings(buildings_path: Path, crs) -> gpd.GeoDataFrame:
    """All buildings with a positive height, in the network CRS, with the spatial index pre-built."""
    buildings = gpd.read_file(buildings_path, columns=["height"])
    buildings = buildings[buildings["height"] > 0].to_crs(crs).reset_index(drop=True)
    buildings.sindex  # build now rather than on the first request
    return buildings


def sun_direction(buildings: gpd.GeoDataFrame, shadow_time: pd.Timestamp) -> tuple[np.ndarray, float]:
    """(unit vector shadows are cast along, in the buildings' CRS; tan(sun altitude))."""
    to_lonlat   = Transformer.from_crs(buildings.crs, "EPSG:4326", always_xy=True)
    from_lonlat = Transformer.from_crs("EPSG:4326", buildings.crs, always_xy=True)

    lon, lat = to_lonlat.transform(*buildings.total_bounds.reshape(2, 2).mean(axis=0))
    sun = get_position(shadow_time, lon, lat)
    if sun["altitude"] <= 0:
        raise ValueError(f"The sun is below the horizon at {shadow_time}")

    # Shadows point along (sin(azimuth), cos(azimuth)) in true east/north (pybdshadow's
    # convention). Grid north in UTM is ~1 degree off true north here, so find the
    # true east/north directions in grid coordinates first.
    x0, y0 = from_lonlat.transform(lon, lat)
    east  = np.subtract(from_lonlat.transform(lon + 1e-4, lat), (x0, y0))
    north = np.subtract(from_lonlat.transform(lon, lat + 1e-4), (x0, y0))
    direction = (math.sin(sun["azimuth"]) * east / np.linalg.norm(east)
                 + math.cos(sun["azimuth"]) * north / np.linalg.norm(north))
    return direction, math.tan(sun["altitude"])


def compute_shadows(buildings: gpd.GeoDataFrame, direction: np.ndarray, tan_altitude: float) -> np.ndarray:
    """
    Shadow shapes for flat-roofed buildings: each wall pushed `height / tan(altitude)`
    away from the sun sweeps a parallelogram. Footprints are included, so paths inside
    buildings count as shaded.
    """
    shadow_length = buildings["height"].to_numpy(dtype=float) / tan_altitude
    coords, idx = shapely.get_coordinates(shapely.get_exterior_ring(buildings.geometry.values), return_index=True)

    # a wall is two consecutive vertices of the same building's ring
    is_wall = idx[:-1] == idx[1:]
    p1, p2 = coords[:-1][is_wall], coords[1:][is_wall]
    offset = shadow_length[idx[:-1][is_wall], None] * direction

    walls = shapely.polygons(np.stack([p1, p2, p2 + offset, p1 + offset, p1], axis=1))
    walls = walls[shapely.area(walls) > 1e-6]  # drop degenerate (zero-area) walls
    return np.concatenate([walls, buildings.geometry.values])


def select_buildings_and_shadows(
    buildings: gpd.GeoDataFrame,
    target_geoms: np.ndarray,
    shadow_time: pd.Timestamp,
    max_shadow_distance_m: float = 600.0,
    shadow_margin_m: float = 30.0,
) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    """
    Keep buildings with a target edge within their shadow length + margin (capped at
    `max_shadow_distance_m`), and return them with their shadow shapes.
    """
    search_box = shapely.box(*shapely.total_bounds(target_geoms)).buffer(max_shadow_distance_m)
    candidates = buildings.iloc[buildings.sindex.query(search_box)]
    if candidates.empty:
        return candidates, np.array([], dtype=object)

    direction, tan_altitude = sun_direction(candidates, shadow_time)
    reach = np.minimum(candidates["height"].to_numpy(dtype=float) / tan_altitude + shadow_margin_m, max_shadow_distance_m)
    near_idx, _ = shapely.STRtree(target_geoms).query(candidates.geometry.values, predicate="dwithin", distance=reach)

    local = candidates.iloc[np.unique(near_idx)]
    return local, compute_shadows(local, direction, tan_altitude)


def rasterize_shadows(shadows: np.ndarray, resolution_m: float = 1.0) -> tuple[np.ndarray, Affine]:
    """Burn shadow shapes into a grid (1 = shaded). Returns (grid, transform)."""
    # snap to whole cells so a given spot always lands in the same cell regardless
    # of which buildings were selected (keeps results stable between queries)
    minx, miny, maxx, maxy = shapely.total_bounds(shadows)
    minx = math.floor(minx / resolution_m) * resolution_m
    miny = math.floor(miny / resolution_m) * resolution_m
    width  = max(1, math.ceil((maxx - minx) / resolution_m))
    height = max(1, math.ceil((maxy - miny) / resolution_m))

    transform = from_origin(minx, miny + height * resolution_m, resolution_m, resolution_m)
    grid = rasterize(((g, 1) for g in shadows), out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
    return grid, transform


def shade_fraction(edge_geom, grid: np.ndarray, transform: Affine, n_samples: int = 20) -> float:
    """Fraction of `n_samples` evenly spaced points on the edge that are shaded (off-grid = sunny)."""
    if edge_geom is None or edge_geom.is_empty:
        return 0.0

    xy = shapely.get_coordinates(shapely.line_interpolate_point(edge_geom, np.linspace(0, 1, n_samples), normalized=True))
    cols = ((xy[:, 0] - transform.c) / transform.a).astype(int)
    rows = ((transform.f - xy[:, 1]) / -transform.e).astype(int)

    h, w = grid.shape
    on_grid = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    return float(grid[rows[on_grid], cols[on_grid]].sum() / n_samples)


def add_shaded_cost(graph: nx.MultiDiGraph, edge_lookup: dict, grid: np.ndarray, transform: Affine, shade_weight: float) -> None:
    """Set `shaded_cost` on every edge: length, up to (1 + shade_weight)x longer if fully sunny."""
    for u, v, key, attrs in graph.edges(keys=True, data=True):
        frac = shade_fraction(edge_lookup.get((u, v, key)), grid, transform)
        attrs["shaded_cost"] = attrs["length"] * (1.0 + shade_weight * (1.0 - frac))


def route_shade_pct(route: dict, grid: np.ndarray | None, transform: Affine | None) -> float:
    """Percentage of the route's length that's shaded."""
    if grid is None or route["route_length_m"] <= 0:
        return 0.0
    shaded_m = sum(e["geometry"].length * shade_fraction(e["geometry"], grid, transform)
                   for e in route["route_edges"] if e["geometry"] is not None)
    return 100.0 * shaded_m / route["route_length_m"]
