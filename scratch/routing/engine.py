"""High-level routing orchestration: shadow-aware route reports."""

from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from .graph import (
    build_narrow_corridor_subgraph,
    compute_shortest_route,
    _coerce_point,
)
from .shadows import (
    annotate_edges_with_shadow,
    select_buildings_and_shadows,
    rasterize_shadows,
    route_shadow_fraction,
)


def compute_shadow_aware_route_report(
    graph: nx.Graph,
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    start_coord: tuple[float, float] | list[float] | Point,
    end_coord: tuple[float, float] | list[float] | Point,
    shadow_time: pd.Timestamp,
    buildings_gdf: gpd.GeoDataFrame,
    input_crs: str = "EPSG:4326",
    route_buffer_m: float = 250.0,
    max_shadow_distance_m: float = 600.0,
    shadow_margin_m: float = 30.0,
    shade_weight: float = 0.75,
    narrow_buffer_m: float = 100.0,
    routing_index: dict[str, Any] | None = None,
) -> dict[str, object]:
    """
    Compute both the fastest and most-shaded walking routes between two points.

    `buildings_gdf` is the full building layer from `load_buildings`, already in
    the network's CRS. Returns a report dict containing both routes, shadow
    geometries, and shade coverage percentages for each route.
    """
    network_crs = str(edges_gdf.crs)
    start_point = _coerce_point(start_coord, input_crs, network_crs)
    end_point   = _coerce_point(end_coord,   input_crs, network_crs)

    display_corridor = LineString([start_point, end_point]).buffer(800.0)
    local_edges = edges_gdf[edges_gdf.geometry.intersects(display_corridor)]

    fastest_route = compute_shortest_route(
        graph=graph,
        nodes_gdf=nodes_gdf,
        edges_gdf=edges_gdf,
        start_coord=start_coord,
        end_coord=end_coord,
        input_crs=input_crs,
        weight_field="length",
        routing_index=routing_index,
        route_buffer_m=route_buffer_m,
    )

    # Only edges near the fastest route are scored for shade, and the shaded route
    # is searched within them, so they're also the only place shadows matter.
    route_graph, edge_lookup = build_narrow_corridor_subgraph(
        graph=graph,
        edges_gdf=edges_gdf,
        routing_index=routing_index,
        fastest_route=fastest_route,
        narrow_buffer_m=narrow_buffer_m,
    )
    target_geoms = np.array(list({id(g): g for g in edge_lookup.values()}.values()), dtype=object)

    local_buildings, shadows_gdf = select_buildings_and_shadows(
        buildings=buildings_gdf,
        target_geoms=target_geoms,
        shadow_time=shadow_time,
        max_shadow_distance_m=max_shadow_distance_m,
        shadow_margin_m=shadow_margin_m,
    )

    grid, transform = None, None
    if not shadows_gdf.empty:
        grid, transform = rasterize_shadows(shadows_gdf)
        annotate_edges_with_shadow(route_graph, edge_lookup, grid, transform, "length", shade_weight)

        shaded_route = compute_shortest_route(
            graph=route_graph,
            nodes_gdf=nodes_gdf,
            edges_gdf=edges_gdf,
            start_coord=start_coord,
            end_coord=end_coord,
            input_crs=input_crs,
            weight_field="shaded_cost",
            routing_index=routing_index,
            route_buffer_m=route_buffer_m,
        )
    else:
        shaded_route = fastest_route

    return {
        "shadow_time":       shadow_time,
        "buildings_gdf":     local_buildings,
        "shadows_gdf":       shadows_gdf,
        "shadow_grid":       grid,
        "shadow_transform":  transform,
        "fastest_route":     fastest_route,
        "shaded_route":      shaded_route,
        "fastest_shade_pct": route_shadow_fraction(fastest_route, grid, transform),
        "shaded_shade_pct":  route_shadow_fraction(shaded_route,  grid, transform),
        "edges_gdf":         local_edges,
    }

