"""Compute fastest, shade-aware, least-climb, and most-tree-cover walking routes between two Toronto points, and plot them."""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from routing import (
    BUILDINGS_PATH,
    TREES_PATH,
    add_climb_cost,
    add_shaded_cost,
    compute_shortest_route,
    load_buildings,
    load_graph_bundle,
    load_trees,
    plot_shadow_route_report,
    rasterize_shadows,
    route_corridor_subgraph,
    route_shade_pct,
    select_buildings_and_shadows,
    select_tree_canopies,
    select_trees_and_shadows,
    sun_direction,
    to_network_point,
)


def load_data():
    """Everything that's loaded once and reused for every route."""
    graph, edges_gdf, routing_index = load_graph_bundle()
    buildings_gdf = load_buildings(BUILDINGS_PATH)
    trees_gdf = load_trees(TREES_PATH)
    return graph, edges_gdf, routing_index, buildings_gdf, trees_gdf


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
    trees, tree_shadows = select_trees_and_shadows(trees_gdf, near_geoms, direction, altitude, shadow_time, shadow_margin_m)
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
        "buildings_gdf":     buildings,
        "trees_gdf":         trees,
        "edges_gdf":         edges_gdf[edges_gdf.geometry.intersects(display_area)],
    }


def main() -> None:
    t0 = time.perf_counter()
    graph, edges_gdf, routing_index, buildings_gdf, trees_gdf = load_data()
    t1 = time.perf_counter()
    print(f"=> load graph + {len(buildings_gdf)} buildings + {len(trees_gdf)} trees: {t1 - t0:.2f}s")

    shadow_time = pd.to_datetime('2026-06-30 14:30:33.959797119').tz_localize('America/Toronto')
    # shadow_time = pd.Timestamp.now(tz="America/Toronto")

    # # distillery district
    # start_coord = (-79.359469, 43.649939)
    # # cn tower
    # end_coord = (-79.385882, 43.642017)

    # cn tower
    start_coord = (-79.385882, 43.642017)
    # eaton center
    end_coord = (-79.379964, 43.652288)
    # cbc building
    # end_coord = (-79.388826, 43.644417)

    report = compute_shadow_aware_route_report(
        graph, edges_gdf, routing_index, buildings_gdf, trees_gdf,
        start_coord=start_coord,
        end_coord=end_coord,
        shadow_time=shadow_time,
        shade_weight=0.75,
    )
    print(f"=> routing + shadows: {time.perf_counter() - t1:.2f}s")

    plot_shadow_route_report(report)
    plt.show()


if __name__ == "__main__":
    main()
