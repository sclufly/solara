"""Graph loading, subgraph construction, and A* path finding."""

import math
import pickle
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from .config import NETWORK_NAME, WALKING_PATHS_DIR


def load_graph_bundle(
    network_name: str = NETWORK_NAME,
    base_dir: Path = WALKING_PATHS_DIR,
) -> tuple[nx.MultiDiGraph, gpd.GeoDataFrame, dict]:
    """Load (graph, edges_gdf, routing_index) from the pickle/parquet bundle."""
    paths = {
        "graph": base_dir / f"{network_name}-walking-paths.pkl",
        "edges": base_dir / f"{network_name}-edges.parquet",
        "index": base_dir / f"{network_name}-routing-index.pkl",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing cached routing files: {', '.join(missing)}")

    with paths["graph"].open("rb") as f:
        graph = pickle.load(f)
    with paths["index"].open("rb") as f:
        routing_index = pickle.load(f)
    edges_gdf = gpd.read_parquet(paths["edges"])

    # optional: node ground elevations, built once by data/build_node_elevations.py
    elevations_path = base_dir / f"{network_name}-node-elevations.parquet"
    if elevations_path.exists():
        elevations = pd.read_parquet(elevations_path)
        nx.set_node_attributes(graph, dict(zip(elevations["node"], elevations["elevation_m"])), "elevation")
    else:
        print(f"No node elevations at {elevations_path}; run data/build_node_elevations.py to add them")

    return graph, edges_gdf, routing_index


def to_network_point(lon_lat: tuple[float, float], crs) -> Point:
    """Convert a (lon, lat) pair into a Point in the network's CRS."""
    return gpd.GeoSeries([Point(lon_lat)], crs="EPSG:4326").to_crs(crs).iloc[0]


def subgraph_within(
    graph: nx.MultiDiGraph,
    edges_gdf: gpd.GeoDataFrame,
    routing_index: dict,
    area,
) -> tuple[nx.MultiDiGraph, dict]:
    """Subgraph of edges whose bounding boxes hit `area`, plus a (u, v, key) -> geometry lookup."""
    rows = edges_gdf.iloc[routing_index["edge_sindex"].query(area)]

    edge_keys, edge_lookup = [], {}
    for u, v, key, geom in zip(rows["u"], rows["v"], rows["key"], rows.geometry):
        edge_keys.append((u, v, key))
        # stored both ways: the graph has an edge in each direction, but the table only one
        edge_lookup[(u, v, key)] = geom
        edge_lookup[(v, u, key)] = geom

    return graph.edge_subgraph(edge_keys).copy(), edge_lookup


def route_corridor_subgraph(
    graph: nx.MultiDiGraph,
    edges_gdf: gpd.GeoDataFrame,
    routing_index: dict,
    route: dict,
    buffer_m: float,
) -> tuple[nx.MultiDiGraph, dict]:
    """Subgraph within `buffer_m` of an existing route."""
    geoms = [e["geometry"] for e in route["route_edges"] if e["geometry"] is not None]
    corridor = gpd.GeoSeries(geoms).union_all().buffer(buffer_m)
    return subgraph_within(graph, edges_gdf, routing_index, corridor)


def compute_shortest_route(
    graph: nx.MultiDiGraph,
    edges_gdf: gpd.GeoDataFrame,
    routing_index: dict,
    start_point: Point,
    end_point: Point,
    weight_field: str = "length",
    buffer_m: float = 250.0,
    retries: int = 2,
) -> dict:
    """
    A* between the nodes nearest two points (in the network CRS), searching only a
    corridor around the straight line between them; the corridor doubles on failure.
    """
    node_tree, node_ids = routing_index["node_tree"], routing_index["node_ids"]
    start_node = node_ids[int(node_tree.query([start_point.x, start_point.y])[1])]
    end_node   = node_ids[int(node_tree.query([end_point.x, end_point.y])[1])]

    straight_line = LineString([start_point, end_point])
    for attempt in range(retries + 1):
        subgraph, edge_lookup = subgraph_within(graph, edges_gdf, routing_index, straight_line.buffer(buffer_m))
        try:
            route_nodes = nx.astar_path(
                subgraph, start_node, end_node,
                heuristic=_straight_line_distance(subgraph, end_node),
                # parallel edges between two nodes, use the cheapest
                weight=lambda u, v, edges: min(attrs[weight_field] for attrs in edges.values()),
            )
            break
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            if attempt == retries:
                raise
            buffer_m *= 2

    route_edges = []
    for u, v in zip(route_nodes[:-1], route_nodes[1:]):
        key, attrs = min(subgraph[u][v].items(), key=lambda item: item[1][weight_field])
        route_edges.append({"length_m": float(attrs["length"]), "geometry": edge_lookup.get((u, v, key))})

    gain_m, loss_m = _elevation_change(graph, route_nodes)
    return {
        "start_point":      start_point,
        "end_point":        end_point,
        "route_nodes":      route_nodes,
        "route_edges":      route_edges,
        "route_length_m":   sum(e["length_m"] for e in route_edges),
        "elevation_gain_m": gain_m,
        "elevation_loss_m": loss_m,
    }


def add_climb_cost(graph: nx.MultiDiGraph, climb_weight: float) -> None:
    """Set `climb_cost` on every edge: length + climb_weight x metres climbed (uphill only)."""
    for u, v, attrs in graph.edges(data=True):
        climb = graph.nodes[v].get("elevation", np.nan) - graph.nodes[u].get("elevation", np.nan)
        attrs["climb_cost"] = attrs["length"] + climb_weight * (climb if climb > 0 else 0.0)  # nan > 0 is False


def _elevation_change(graph: nx.MultiDiGraph, route_nodes: list) -> tuple[float | None, float | None]:
    """Total metres climbed and descended along the route (None if elevations weren't loaded)."""
    z = np.array([graph.nodes[n].get("elevation", np.nan) for n in route_nodes], dtype=float)
    z = z[np.isfinite(z)]  # skip the few nodes with no nearby ground point
    if len(z) < 2:
        return None, None
    steps = np.diff(z)
    return float(steps[steps > 0].sum()), float(-steps[steps < 0].sum())


def _straight_line_distance(graph: nx.MultiDiGraph, target):
    tx, ty = graph.nodes[target]["x"], graph.nodes[target]["y"]
    return lambda node, _: math.hypot(graph.nodes[node]["x"] - tx, graph.nodes[node]["y"] - ty)
