"""Compute a fastest and a shade-aware walking route between two Toronto points, and plot them."""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from routing import (
    BUILDINGS_PATH,
    add_shaded_cost,
    compute_shortest_route,
    load_buildings,
    load_graph_bundle,
    plot_shadow_route_report,
    rasterize_shadows,
    route_corridor_subgraph,
    route_shade_pct,
    select_buildings_and_shadows,
    to_network_point,
)


def load_data():
    """Everything that's loaded once and reused for every route."""
    graph, edges_gdf, routing_index = load_graph_bundle()
    buildings_gdf = load_buildings(BUILDINGS_PATH, crs=edges_gdf.crs)
    return graph, edges_gdf, routing_index, buildings_gdf


def compute_shadow_aware_route_report(
    graph,
    edges_gdf,
    routing_index,
    buildings_gdf,
    start_coord: tuple[float, float],
    end_coord: tuple[float, float],
    shadow_time: pd.Timestamp,
    route_buffer_m: float = 250.0,
    narrow_buffer_m: float = 100.0,
    shade_weight: float = 0.75,
    max_shadow_distance_m: float = 600.0,
    shadow_margin_m: float = 30.0,
) -> dict:
    """Fastest and shade-aware routes between two (lon, lat) points, with their shade %."""
    start_point = to_network_point(start_coord, edges_gdf.crs)
    end_point   = to_network_point(end_coord,   edges_gdf.crs)

    fastest = compute_shortest_route(graph, edges_gdf, routing_index, start_point, end_point, "length", route_buffer_m)

    # the shade-aware route is searched only near the fastest route
    near_graph, edge_lookup = route_corridor_subgraph(graph, edges_gdf, routing_index, fastest, narrow_buffer_m)
    near_geoms = np.array(list({id(g): g for g in edge_lookup.values()}.values()))

    buildings, shadows = select_buildings_and_shadows(
        buildings_gdf, near_geoms, shadow_time, max_shadow_distance_m, shadow_margin_m,
    )

    grid, transform = None, None
    shaded = fastest
    if len(shadows):
        grid, transform = rasterize_shadows(shadows)
        add_shaded_cost(near_graph, edge_lookup, grid, transform, shade_weight)
        shaded = compute_shortest_route(near_graph, edges_gdf, routing_index, start_point, end_point, "shaded_cost", route_buffer_m)

    display_area = LineString([start_point, end_point]).buffer(800.0)
    return {
        "fastest_route":     fastest,
        "shaded_route":      shaded,
        "fastest_shade_pct": route_shade_pct(fastest, grid, transform),
        "shaded_shade_pct":  route_shade_pct(shaded, grid, transform),
        "shadow_grid":       grid,
        "shadow_transform":  transform,
        "buildings_gdf":     buildings,
        "edges_gdf":         edges_gdf[edges_gdf.geometry.intersects(display_area)],
    }


def main() -> None:
    t0 = time.perf_counter()
    graph, edges_gdf, routing_index, buildings_gdf = load_data()
    t1 = time.perf_counter()
    print(f"=> load graph + {len(buildings_gdf)} buildings: {t1 - t0:.2f}s")

    shadow_time = pd.to_datetime('2026-06-30 14:30:33.959797119').tz_localize('America/Toronto')
    # shadow_time = pd.Timestamp.now(tz="America/Toronto")

    # distillery district
    start_coord = (-79.359469, 43.649939)
    # cn tower
    end_coord = (-79.385882, 43.642017)

    # # cn tower
    # start_coord = (-79.385882, 43.642017)
    # # eaton center
    # end_coord = (-79.379964, 43.652288)
    # cbc building
    # end_coord = (-79.388826, 43.644417)

    report = compute_shadow_aware_route_report(
        graph, edges_gdf, routing_index, buildings_gdf,
        start_coord=start_coord,
        end_coord=end_coord,
        shadow_time=shadow_time,
        shade_weight=0.75,
    )
    print(f"=> routing + shadows: {time.perf_counter() - t1:.2f}s")

    fig, ax = plot_shadow_route_report(report)
    fastest, shaded = report["fastest_route"], report["shaded_route"]
    stats = [
        f"Shadow time: {shadow_time.strftime('%Y-%m-%d %H:%M %Z')}",
        f"Fastest route: {fastest['route_length_m']:.1f} m  |  {len(fastest['route_nodes'])} nodes  |  {report['fastest_shade_pct']:.1f}% shade",
        f"Shade-aware route: {shaded['route_length_m']:.1f} m  |  {len(shaded['route_nodes'])} nodes  |  {report['shaded_shade_pct']:.1f}% shade",
    ]
    ax.text(
        0.01, 0.01, "\n\n".join(stats),
        transform=ax.transAxes, fontsize=9, verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8, edgecolor="none"),
    )
    plt.show()


if __name__ == "__main__":
    main()
