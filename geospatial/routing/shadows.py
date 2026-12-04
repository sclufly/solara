"""Building and tree shadows: computation, rasterization, and shade scoring for edges."""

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

from .config import CANOPY_HEIGHT_RATIO, CANOPY_RADIUS_RATIO, LEAF_ON_MONTHS, SHADE_GRID_RESOLUTION_M, TREE_COVER_DISTANCE_M


def load_buildings(buildings_path: Path) -> gpd.GeoDataFrame:
    """Building parts with height (from data/clean_buildings.py, already in the network CRS), spatial index pre-built."""
    buildings = gpd.read_parquet(buildings_path, columns=["height", "geometry"])
    buildings.sindex
    return buildings


def load_trees(trees_path: Path) -> gpd.GeoDataFrame:
    """Tree points with height (from data/clean_trees.py, already in the network CRS), spatial index pre-built."""
    trees = gpd.read_parquet(trees_path)
    trees.sindex
    return trees


def sun_direction(geoms: np.ndarray, crs, shadow_time: pd.Timestamp) -> tuple[np.ndarray, float]:
    """(unit vector shadows are cast along, in `crs`; sun altitude in radians), at the centre of `geoms`."""
    to_lonlat   = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    from_lonlat = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    lon, lat = to_lonlat.transform(*shapely.total_bounds(geoms).reshape(2, 2).mean(axis=0))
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
    return direction, sun["altitude"]


def building_shadows(buildings: gpd.GeoDataFrame, direction: np.ndarray, altitude: float) -> np.ndarray:
    """
    Shadow shapes for flat-roofed buildings: each wall pushed `height / tan(altitude)`
    away from the sun sweeps a parallelogram. Footprints are included, so paths inside
    buildings count as shaded.
    """
    shadow_length = buildings["height"].to_numpy(dtype=float) / math.tan(altitude)
    coords, idx = shapely.get_coordinates(shapely.get_exterior_ring(buildings.geometry.values), return_index=True)

    # a wall is two consecutive vertices of the same building's ring
    is_wall = idx[:-1] == idx[1:]
    p1, p2 = coords[:-1][is_wall], coords[1:][is_wall]
    offset = shadow_length[idx[:-1][is_wall], None] * direction

    walls = shapely.polygons(np.stack([p1, p2, p2 + offset, p1 + offset, p1], axis=1))
    walls = walls[shapely.area(walls) > 1e-6]  # drop degenerate (zero-area) walls
    return np.concatenate([walls, buildings.geometry.values])


def tree_shadows(trees: gpd.GeoDataFrame, direction: np.ndarray, altitude: float, n_points: int = 16) -> np.ndarray:
    """
    Canopy shadows, treating each canopy as a sphere of radius CANOPY_RADIUS_RATIO x height
    centred at CANOPY_HEIGHT_RATIO x height.
    """
    height = trees["height"].to_numpy(dtype=float)
    radius = CANOPY_RADIUS_RATIO * height
    centre = shapely.get_coordinates(trees.geometry.values) + (CANOPY_HEIGHT_RATIO * height / math.tan(altitude))[:, None] * direction

    across = np.array([-direction[1], direction[0]])
    angle = np.linspace(0, 2 * math.pi, n_points + 1)  # last point closes the ring
    ring = (np.cos(angle)[:, None] * across + (np.sin(angle) / math.sin(altitude))[:, None] * direction)  # (n_points+1, 2)
    return shapely.polygons(centre[:, None, :] + radius[:, None, None] * ring[None, :, :])


def _within_reach(candidates: gpd.GeoDataFrame, target_geoms: np.ndarray, reach: np.ndarray) -> gpd.GeoDataFrame:
    """Candidates with any target geometry within their own reach distance."""
    near_idx, _ = shapely.STRtree(target_geoms).query(candidates.geometry.values, predicate="dwithin", distance=reach)
    return candidates.iloc[np.unique(near_idx)]


def select_buildings_and_shadows(
    buildings: gpd.GeoDataFrame,
    target_geoms: np.ndarray,
    direction: np.ndarray,
    altitude: float,
    max_shadow_distance_m: float = 600.0,
    shadow_margin_m: float = 30.0,
) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    """Buildings with a target edge within their shadow length + margin (capped), and their shadows."""
    search_box = shapely.box(*shapely.total_bounds(target_geoms)).buffer(max_shadow_distance_m)
    candidates = buildings.iloc[buildings.sindex.query(search_box)]

    shadow_length = candidates["height"].to_numpy(dtype=float) / math.tan(altitude)
    local = _within_reach(candidates, target_geoms, np.minimum(shadow_length + shadow_margin_m, max_shadow_distance_m))
    return local, (building_shadows(local, direction, altitude) if len(local) else np.array([], dtype=object))


def select_trees_and_shadows(
    trees: gpd.GeoDataFrame,
    target_geoms: np.ndarray,
    direction: np.ndarray,
    altitude: float,
    shadow_time: pd.Timestamp,
    shadow_margin_m: float = 30.0,
) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    """Trees whose canopy shadow can reach a target edge (+ margin), and their shadows. None outside leaf-on months."""
    if shadow_time.month not in LEAF_ON_MONTHS or trees.empty:
        return trees.iloc[:0], np.array([], dtype=object)

    # farthest a canopy shadow reaches from its trunk, for the tallest tree (heights are capped at 40 m)
    max_height = float(trees["height"].max())
    max_reach = max_height * (CANOPY_HEIGHT_RATIO / math.tan(altitude) + CANOPY_RADIUS_RATIO / math.sin(altitude))
    search_box = shapely.box(*shapely.total_bounds(target_geoms)).buffer(max_reach + shadow_margin_m)
    candidates = trees.iloc[trees.sindex.query(search_box)]

    height = candidates["height"].to_numpy(dtype=float)
    reach = height * (CANOPY_HEIGHT_RATIO / math.tan(altitude) + CANOPY_RADIUS_RATIO / math.sin(altitude)) + shadow_margin_m
    local = _within_reach(candidates, target_geoms, reach)
    return local, (tree_shadows(local, direction, altitude) if len(local) else np.array([], dtype=object))


def select_display_trees(trees: gpd.GeoDataFrame, target_geoms: np.ndarray, margin_m: float = 30.0) -> gpd.GeoDataFrame:
    """Trees whose canopy is within margin_m of a target edge, for drawing. Year-round, unlike their shadows."""
    if trees.empty:
        return trees
    max_radius = CANOPY_RADIUS_RATIO * float(trees["height"].max()) + margin_m
    candidates = trees.iloc[trees.sindex.query(shapely.box(*shapely.total_bounds(target_geoms)).buffer(max_radius))]
    return _within_reach(candidates, target_geoms, CANOPY_RADIUS_RATIO * candidates["height"].to_numpy(dtype=float) + margin_m)


def select_tree_canopies(trees: gpd.GeoDataFrame, target_geoms: np.ndarray, extra_m: float = TREE_COVER_DISTANCE_M) -> np.ndarray:
    """
    Tree cover shapes that touch a target edge.
    """
    if trees.empty:
        return np.array([], dtype=object)
    max_radius = CANOPY_RADIUS_RATIO * float(trees["height"].max()) + extra_m
    candidates = trees.iloc[trees.sindex.query(shapely.box(*shapely.total_bounds(target_geoms)).buffer(max_radius))]
    radius = CANOPY_RADIUS_RATIO * candidates["height"].to_numpy(dtype=float) + extra_m
    near_idx, _ = shapely.STRtree(target_geoms).query(candidates.geometry.values, predicate="dwithin", distance=radius)
    keep = np.unique(near_idx)
    return shapely.buffer(candidates.geometry.values[keep], radius[keep], quad_segs=4)


def rasterize_shadows(shadows: np.ndarray, resolution_m: float = SHADE_GRID_RESOLUTION_M) -> tuple[np.ndarray, Affine]:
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


def shade_fraction(edge_geom, grid: np.ndarray, transform: Affine, spacing_m: float = SHADE_GRID_RESOLUTION_M) -> float:
    """Fraction of points sampled every `spacing_m` along the edge that are shaded (off-grid = sunny)."""
    if edge_geom is None or edge_geom.is_empty:
        return 0.0

    n_samples = max(2, math.ceil(edge_geom.length / spacing_m) + 1)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(edge_geom, np.linspace(0, 1, n_samples), normalized=True))
    cols = ((xy[:, 0] - transform.c) / transform.a).astype(int)
    rows = ((transform.f - xy[:, 1]) / -transform.e).astype(int)

    h, w = grid.shape
    on_grid = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    return float(grid[rows[on_grid], cols[on_grid]].sum() / n_samples)


def add_shaded_cost(
    graph: nx.MultiDiGraph, edge_lookup: dict, grid: np.ndarray, transform: Affine, shade_weight: float, cost_attr: str = "shaded_cost",
) -> None:
    """Set `cost_attr` on every edge: length, up to (1 + shade_weight)x longer if not covered at all by the grid."""
    for u, v, key, attrs in graph.edges(keys=True, data=True):
        frac = shade_fraction(edge_lookup.get((u, v, key)), grid, transform)
        attrs[cost_attr] = attrs["length"] * (1.0 + shade_weight * (1.0 - frac))


def route_shade_pct(route: dict, grid: np.ndarray | None, transform: Affine | None) -> float:
    """Percentage of the route's length that's shaded."""
    if grid is None or route["route_length_m"] <= 0:
        return 0.0
    shaded_m = sum(e["geometry"].length * shade_fraction(e["geometry"], grid, transform)
                   for e in route["route_edges"] if e["geometry"] is not None)
    return 100.0 * shaded_m / route["route_length_m"]
