"""Compute fastest, shade-aware, least-climb, and most-tree-cover walking routes between two Toronto points, and plot them."""

import time

import matplotlib.pyplot as plt
import pandas as pd

from routing import compute_shadow_aware_route_report, load_data, plot_shadow_route_report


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
