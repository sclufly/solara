"""GeoJSON (WGS84) version of a shadow route report, for the web map."""

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import MultiLineString

from .config import CANOPY_RADIUS_RATIO, ROUTES

SHADOW_SIMPLIFY_M = 0.25  # half a shade grid cell
COORD_DECIMALS = 6        # ~0.1 m


def report_to_geojson(report: dict) -> dict:
    """
    Routes (with their stats), shadows, buildings, tree canopies, streets, and start/end
    points as GeoJSON FeatureCollections in EPSG:4326, plus the shadow time and map bounds.
    """
    crs = report["edges_gdf"].crs
    fastest = report["fastest_route"]

    routes = gpd.GeoDataFrame([_route_properties(report, key, label, colour, width) for key, label, colour, width in ROUTES],
                              geometry=[_route_geometry(report[f"{key}_route"]) for key, *_ in ROUTES], crs=crs)

    shadows = report["shadow_geoms"]
    if len(shadows):
        shadows = shapely.get_parts(shapely.union_all(shadows).simplify(SHADOW_SIMPLIFY_M))
    shadows = gpd.GeoDataFrame(geometry=list(shadows), crs=crs)

    buildings = report["buildings_gdf"]
    buildings = gpd.GeoDataFrame({"height": buildings["height"].round(1).to_numpy()}, geometry=buildings.geometry.values, crs=crs)

    trees = report["trees_gdf"]
    canopies = gpd.GeoDataFrame(geometry=trees.geometry.buffer(CANOPY_RADIUS_RATIO * trees["height"], quad_segs=4).values, crs=crs)

    streets = gpd.GeoDataFrame(geometry=report["edges_gdf"].geometry.values, crs=crs)
    points = gpd.GeoDataFrame({"role": ["start", "end"]}, geometry=[fastest["start_point"], fastest["end_point"]], crs=crs)

    routes_wgs84 = routes.to_crs("EPSG:4326")
    return {
        "shadow_time": report["shadow_time"].isoformat(),
        "bounds":      [round(float(v), COORD_DECIMALS) for v in
                        shapely.total_bounds(np.concatenate([routes_wgs84.geometry.values, points.to_crs("EPSG:4326").geometry.values]))],
        "routes":      _feature_collection(routes),
        "shadows":     _feature_collection(shadows),
        "buildings":   _feature_collection(buildings),
        "trees":       _feature_collection(canopies),
        "streets":     _feature_collection(streets),
        "points":      _feature_collection(points),
    }


def _route_properties(report: dict, key: str, label: str, colour: str, width: float) -> dict:
    route = report[f"{key}_route"]
    gain, loss = route["elevation_gain_m"], route["elevation_loss_m"]
    return {
        "key":              key,
        "label":            label,
        "color":            colour,
        "width":            width,
        "length_m":         round(float(route["route_length_m"]), 1),
        "n_nodes":          len(route["route_nodes"]),
        "shade_pct":        round(float(report[f"{key}_shade_pct"]), 1),
        "tree_pct":         round(float(report[f"{key}_tree_pct"]), 1),
        "elevation_gain_m": None if gain is None else round(gain, 1),
        "elevation_loss_m": None if loss is None else round(loss, 1),
    }


def _route_geometry(route: dict) -> MultiLineString:
    return MultiLineString([e["geometry"] for e in route["route_edges"] if e["geometry"] is not None])


def _feature_collection(gdf: gpd.GeoDataFrame) -> dict:
    gdf = gdf[~gdf.geometry.is_empty].to_crs("EPSG:4326")
    gdf = gdf.set_geometry(shapely.transform(gdf.geometry.values, lambda xy: np.round(xy, COORD_DECIMALS)))
    return gdf.to_geo_dict(drop_id=True)
