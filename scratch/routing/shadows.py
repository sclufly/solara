"""Building shadow computation, rasterization, and edge annotation."""

import math
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from pybdshadow.pybdshadow import get_position
from pyproj import Transformer
from rasterio.features import rasterize as rio_rasterize
from rasterio.transform import Affine, from_origin


# ---------------------------------------------------------------------------
# Buildings (loaded once at startup)
# ---------------------------------------------------------------------------

def load_buildings(buildings_path: str | Path, crs: str) -> gpd.GeoDataFrame:
    """
    Load every building with a positive height, reprojected into the routing CRS
    (metres). Its spatial index is built here too, so per-request lookups are fast.
    """
    buildings = gpd.read_file(buildings_path, columns=["height"])
    buildings = buildings[buildings["height"].fillna(0) > 0]
    buildings = buildings.to_crs(crs).reset_index(drop=True)
    buildings.sindex  # build the spatial index now rather than on the first request
    return buildings


def buildings_near(buildings: gpd.GeoDataFrame, area: object) -> gpd.GeoDataFrame:
    """Buildings whose bounding boxes intersect `area`."""
    return buildings.iloc[buildings.sindex.query(area)]


# ---------------------------------------------------------------------------
# Shadow computation
# ---------------------------------------------------------------------------

def sun_direction(buildings: gpd.GeoDataFrame, shadow_time: pd.Timestamp) -> tuple[np.ndarray, float]:
    """
    Direction a shadow is cast in, as a unit vector in the buildings' projected CRS,
    plus tan(sun altitude). Raises if the sun is below the horizon.
    """
    # Sun position at the centre of the area, in lon/lat (what the sun calculator expects).
    cx, cy = buildings.total_bounds.reshape(2, 2).mean(axis=0)
    to_lonlat = Transformer.from_crs(buildings.crs, "EPSG:4326", always_xy=True)
    lon, lat = to_lonlat.transform(cx, cy)
    sun = get_position(shadow_time, lon, lat)
    if sun["altitude"] <= 0:
        raise ValueError(f"The sun is below the horizon at {shadow_time}")

    # Same convention as pybdshadow: offset = (sin(azimuth), cos(azimuth)) in true (east, north).
    # A projected CRS's grid north is slightly rotated from true north (~1 degree in UTM 17N
    # around Toronto), so convert true east/north into grid directions before using them.
    from_lonlat = Transformer.from_crs("EPSG:4326", buildings.crs, always_xy=True)
    d = 1e-4
    x0, y0 = from_lonlat.transform(lon, lat)
    xe, ye = from_lonlat.transform(lon + d, lat)
    xn, yn = from_lonlat.transform(lon, lat + d)
    east  = np.array([xe - x0, ye - y0]); east  /= np.linalg.norm(east)
    north = np.array([xn - x0, yn - y0]); north /= np.linalg.norm(north)

    direction = math.sin(sun["azimuth"]) * east + math.cos(sun["azimuth"]) * north
    return direction, math.tan(sun["altitude"])


def compute_shadows(buildings: gpd.GeoDataFrame, direction: np.ndarray, tan_altitude: float) -> gpd.GeoDataFrame:
    """
    Ground shadows for flat-roofed buildings, in the buildings' (projected) CRS.

    Each wall (consecutive pair of footprint vertices) sweeps out a parallelogram
    when pushed `height / tan(sun altitude)` metres away from the sun. A building's
    shadow is the union of its walls' parallelograms and its own footprint. The
    footprints are included on purpose: paths inside buildings count as shaded.

    `direction` and `tan_altitude` come from `sun_direction`.
    Shapes are returned individually (not merged) since they're only rasterized.
    """
    shadow_length = buildings["height"].to_numpy(dtype=float) / tan_altitude

    rings = shapely.get_exterior_ring(buildings.geometry.values)
    coords, building_idx = shapely.get_coordinates(rings, return_index=True)

    # A wall is two consecutive vertices that belong to the same ring.
    is_wall = building_idx[:-1] == building_idx[1:]
    p1  = coords[:-1][is_wall]
    p2  = coords[1:][is_wall]
    off = shadow_length[building_idx[:-1][is_wall], None] * direction

    walls = shapely.polygons(np.stack([p1, p2, p2 + off, p1 + off, p1], axis=1))
    walls = walls[shapely.area(walls) > 1e-6]  # drop zero-area (degenerate) walls

    return gpd.GeoDataFrame(
        geometry=np.concatenate([walls, buildings.geometry.values]),
        crs=buildings.crs,
    )


def select_buildings_and_shadows(
    buildings: gpd.GeoDataFrame,
    target_geoms: np.ndarray,
    shadow_time: pd.Timestamp,
    max_shadow_distance_m: float = 600.0,
    shadow_margin_m: float = 30.0,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Pick only the buildings whose shadows can reach `target_geoms` (the street
    edges we'll score), then compute their shadows.

    A building is kept if any target edge lies within its own shadow length,
    height / tan(sun altitude), plus `shadow_margin_m`, capped at
    `max_shadow_distance_m`. The margin doesn't change routing results (a shadow
    can't reach past its length); it just includes some nearby buildings for plot
    context. There is no directional cut, so buildings on the non-sun side are kept
    whenever they're close enough.
    """
    empty = gpd.GeoDataFrame(geometry=[], crs=buildings.crs)
    if len(target_geoms) == 0:
        return buildings.iloc[:0], empty

    # Cheap first pass: everything within the cap of the target area's bounding box.
    minx, miny, maxx, maxy = shapely.total_bounds(target_geoms)
    search_box = shapely.box(minx, miny, maxx, maxy).buffer(max_shadow_distance_m)
    candidates = buildings_near(buildings, search_box)
    if candidates.empty:
        return candidates, empty

    direction, tan_altitude = sun_direction(candidates, shadow_time)

    # Precise pass: is any target edge within this building's own shadow length (+ margin)?
    shadow_length = candidates["height"].to_numpy(dtype=float) / tan_altitude
    reach = np.minimum(shadow_length + shadow_margin_m, max_shadow_distance_m)
    edge_tree = shapely.STRtree(target_geoms)
    building_idx, _ = edge_tree.query(candidates.geometry.values, predicate="dwithin", distance=reach)
    local = candidates.iloc[np.unique(building_idx)]

    if local.empty:
        return local, empty
    return local, compute_shadows(local, direction, tan_altitude)


# ---------------------------------------------------------------------------
# Rasterization
# ---------------------------------------------------------------------------

def rasterize_shadows(
    shadows_gdf: gpd.GeoDataFrame,
    resolution_m: float = 1.0,
) -> tuple[np.ndarray, Affine]:
    """
    Burn every shadow shape (building footprints included) into a uint8 grid:
    1 = shaded, 0 = sunny. Returns (grid, transform).
    """
    # Snap the grid to whole multiples of the resolution, so a given spot always falls
    # in the same cell no matter which buildings were selected. Otherwise edges that
    # run along a shadow boundary flip between shaded/sunny from query to query.
    minx, miny, maxx, maxy = shadows_gdf.total_bounds
    minx = math.floor(minx / resolution_m) * resolution_m
    miny = math.floor(miny / resolution_m) * resolution_m
    width  = max(1, math.ceil((maxx - minx) / resolution_m))
    height = max(1, math.ceil((maxy - miny) / resolution_m))

    transform = from_origin(minx, miny + height * resolution_m, resolution_m, resolution_m)
    grid = rio_rasterize(
        ((geom, 1) for geom in shadows_gdf.geometry.values),
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )
    return grid, transform


def shadow_fraction_from_raster(
    edge_geom,
    grid: np.ndarray,
    transform: Affine,
    n_samples: int = 20,
) -> float:
    """Sample an edge against the shadow grid; return its shaded fraction [0, 1]."""
    if edge_geom is None or edge_geom.is_empty:
        return 0.0

    pts = shapely.line_interpolate_point(edge_geom, np.linspace(0, 1, n_samples), normalized=True)
    xy  = shapely.get_coordinates(pts)

    cols = ((xy[:, 0] - transform.c) / transform.a).astype(int)
    rows = ((transform.f - xy[:, 1]) / -transform.e).astype(int)

    h, w  = grid.shape
    valid = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    if not valid.any():
        return 0.0

    # Samples off the grid are sunny (no shadow was computed there).
    return float(grid[rows[valid], cols[valid]].sum() / n_samples)


# ---------------------------------------------------------------------------
# Edge annotation
# ---------------------------------------------------------------------------

def annotate_edges_with_shadow(
    route_graph: nx.MultiDiGraph,
    edge_lookup: dict,
    grid: np.ndarray,
    transform: Affine,
    weight_field: str,
    shade_weight: float,
) -> None:
    for u, v, key, attrs in route_graph.edges(keys=True, data=True):
        geom = edge_lookup.get((u, v, key))
        frac = shadow_fraction_from_raster(geom, grid, transform) if geom is not None else 0.0
        base = float(attrs.get(weight_field, attrs.get("length", 0.0)))
        attrs["shaded_cost"] = base * (1.0 + shade_weight * (1.0 - frac))


# ---------------------------------------------------------------------------
# Route shadow reporting
# ---------------------------------------------------------------------------

def route_shadow_fraction(
    route: dict[str, object],
    grid: np.ndarray | None,
    transform: Affine | None,
) -> float:
    """Percentage of route length in shade (shadow or inside a building), from the shadow grid."""
    if grid is None or route.get("route_length_m", 0.0) <= 0:
        return 0.0

    shaded_m = 0.0
    for edge in route["route_edges"]:
        geom = edge.get("geometry")
        if geom is not None and not geom.is_empty:
            shaded_m += geom.length * shadow_fraction_from_raster(geom, grid, transform)

    return float(100.0 * shaded_m / route["route_length_m"])
