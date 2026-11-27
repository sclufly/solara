"""Run a shadow-aware route between two Toronto points and plot it."""

import time

import matplotlib.pyplot as plt
import pandas as pd

from routing import (
    DEFAULT_BUILDINGS_PATH,
    DEFAULT_NETWORK_NAME,
    compute_shadow_aware_route_report,
    load_buildings,
    load_graph_bundle,
    plot_shadow_route_report,
)


def main() -> None:
    t0 = time.perf_counter()

    graph, nodes_gdf, edges_gdf, metadata, routing_index = load_graph_bundle(network_name=DEFAULT_NETWORK_NAME)
    shadow_time = pd.to_datetime('2026-06-30 14:30:33.959797119').tz_localize('America/Toronto')
    # shadow_time = pd.Timestamp.now(tz="America/Toronto")

    print(f"nodes table rows={len(nodes_gdf)}")
    print(f"edges table rows={len(edges_gdf)}")
    print(f"dataset={metadata['network_name']}")
    print(f"weight field={metadata['weight_field']}")
    print(f"bundle format={metadata['bundle_format']}")

    t1 = time.perf_counter()
    print("=> load graph bundle:", t1 - t0)

    buildings_gdf = load_buildings(DEFAULT_BUILDINGS_PATH, crs=edges_gdf.crs)
    print(f"buildings rows={len(buildings_gdf)}")

    t2 = time.perf_counter()
    print("=> load buildings:", t2 - t1)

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
        graph=graph,
        nodes_gdf=nodes_gdf,
        edges_gdf=edges_gdf,
        start_coord=start_coord,
        end_coord=end_coord,
        input_crs="EPSG:4326",
        shadow_time=shadow_time,
        buildings_gdf=buildings_gdf,
        routing_index=routing_index,
        route_buffer_m=250.0,
        max_shadow_distance_m=600.0,
        shade_weight=0.75,
    )

    t3 = time.perf_counter()
    print("=> routing + shadows:", t3 - t2)

    fig, ax = plot_shadow_route_report(report)

    stats = [
        f"Shadow time: {shadow_time.strftime('%Y-%m-%d %H:%M %Z')}",
        "",
        f"Fastest route: {report['fastest_route']['route_length_m']:.1f} m  |  "
        f"{len(report['fastest_route']['route_nodes'])} nodes  |  "
        f"{report['fastest_shade_pct']:.1f}% shade",
        "",
        f"Shade-aware route: {report['shaded_route']['route_length_m']:.1f} m  |  "
        f"{len(report['shaded_route']['route_nodes'])} nodes  |  "
        f"{report['shaded_shade_pct']:.1f}% shade",
    ]

    ax.text(
        0.01, 0.01,
        "\n".join(stats),
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8, edgecolor="none"),
    )

    plt.show()


if __name__ == "__main__":
    main()
