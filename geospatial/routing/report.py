"""Fastest, shade-aware, least-climb, and most-tree-cover walking routes between two points."""

import numpy as np
import pandas as pd
from shapely.geometry import LineString

from .graph import add_climb_cost, compute_shortest_route, route_corridor_subgraph, to_network_point
from .shadows import (
    add_shaded_cost,
    rasterize_shadows,
    route_shade_pct,
    select_buildings_and_shadows,
    select_display_trees,
    select_tree_canopies,
    select_trees_and_shadows,
    sun_direction,
)


def compute_shadow_aware_route_report(
    graph,
    edges_gdf,
    routing_index,
    buildings_gdf,
    trees_gdf,
    start_coord: tuple[float, float],
    end_coord: tuple[float, float],
    shadow_time: pd.Timestamp,
    route_buffer_m: float = 250.0,
    narrow_buffer_m: float = 250.0,
    shade_weight: float = 0.75,
    climb_weight: float = 10.0,
    tree_weight: float = 0.75,
    max_shadow_distance_m: float = 600.0,
    shadow_margin_m: float = 30.0,
) -> dict:
    """
    Fastest, shade-aware, least-climb ("elevation"), and most-tree-cover ("nature") routes
    between two (lon, lat) points, with each route's shade % and tree cover %.
    climb_weight: metres of extra walking that 1 m of climbing is worth.
    """
    start_point = to_network_point(start_coord, edges_gdf.crs)
    end_point   = to_network_point(end_coord,   edges_gdf.crs)

    fastest = compute_shortest_route(graph, edges_gdf, routing_index, start_point, end_point, "length", route_buffer_m)

    # the shade-aware, elevation, and nature routes are searched only within narrow_buffer_m of the
    # fastest route
    near_graph, edge_lookup = route_corridor_subgraph(graph, edges_gdf, routing_index, fastest, narrow_buffer_m)
    near_geoms = np.array(list({id(g): g for g in edge_lookup.values()}.values()))

    direction, altitude = sun_direction(near_geoms, edges_gdf.crs, shadow_time)
    buildings, building_shadows = select_buildings_and_shadows(
        buildings_gdf, near_geoms, direction, altitude, max_shadow_distance_m, shadow_margin_m,
    )
    _, tree_shadows = select_trees_and_shadows(trees_gdf, near_geoms, direction, altitude, shadow_time, shadow_margin_m)
    shadows = np.concatenate([building_shadows, tree_shadows])

    grid, transform = None, None
    shaded = fastest
    if len(shadows):
        grid, transform = rasterize_shadows(shadows)
        add_shaded_cost(near_graph, edge_lookup, grid, transform, shade_weight)
        shaded = compute_shortest_route(near_graph, edges_gdf, routing_index, start_point, end_point, "shaded_cost", route_buffer_m)

    add_climb_cost(near_graph, climb_weight)
    elevation = compute_shortest_route(near_graph, edges_gdf, routing_index, start_point, end_point, "climb_cost", route_buffer_m)

    canopies = select_tree_canopies(trees_gdf, near_geoms)
    tree_grid, tree_transform = None, None
    nature = fastest
    if len(canopies):
        tree_grid, tree_transform = rasterize_shadows(canopies)
        add_shaded_cost(near_graph, edge_lookup, tree_grid, tree_transform, tree_weight, cost_attr="tree_cost")
        nature = compute_shortest_route(near_graph, edges_gdf, routing_index, start_point, end_point, "tree_cost", route_buffer_m)

    display_area = LineString([start_point, end_point]).buffer(800.0)
    routes = {"fastest": fastest, "shaded": shaded, "elevation": elevation, "nature": nature}
    return {
        "shadow_time":       shadow_time,
        **{f"{name}_route":     route for name, route in routes.items()},
        **{f"{name}_shade_pct": route_shade_pct(route, grid, transform) for name, route in routes.items()},
        **{f"{name}_tree_pct":  route_shade_pct(route, tree_grid, tree_transform) for name, route in routes.items()},
        "shadow_grid":       grid,
        "shadow_transform":  transform,
        "shadow_geoms":      shadows,
        "buildings_gdf":     buildings,
        "trees_gdf":         select_display_trees(trees_gdf, near_geoms, shadow_margin_m),
        "edges_gdf":         edges_gdf[edges_gdf.geometry.intersects(display_area)],
    }
