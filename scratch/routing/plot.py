"""Matplotlib plot of a shadow route report."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from .config import CANOPY_RADIUS_RATIO

ROUTES = [
    ("nature",    "Nature route",      "#15803d", 7.5),  # green
    ("elevation", "Elevation route",   "#9333ea", 5.5),  # purple
    ("shaded",    "Shade-aware route", "#0891b2", 3.5),  # blue
    ("fastest",   "Fastest route",     "#f97316", 1.5),  # orange
]


def plot_shadow_route_report(report: dict) -> tuple[plt.Figure, plt.Axes]:
    """Plot shadows, streets, buildings, and all four routes."""
    fig, ax = plt.subplots(figsize=(12, 12))
    fastest = report["fastest_route"]

    grid, transform = report["shadow_grid"], report["shadow_transform"]
    if grid is not None:
        # draw the shadow grid routing used
        h, w = grid.shape
        extent = (transform.c, transform.c + w * transform.a, transform.f + h * transform.e, transform.f)
        ax.imshow(grid, extent=extent, cmap=ListedColormap([(0, 0, 0, 0), (0.055, 0.196, 0.42, 0.35)]),
                  vmin=0, vmax=1, interpolation="antialiased", interpolation_stage="rgba", zorder=1)

    if not report["edges_gdf"].empty:
        report["edges_gdf"].plot(ax=ax, linewidths=1.0, color="#9c9c9c", alpha=0.6, zorder=2)
    if not report["trees_gdf"].empty:
        # canopies (radius = CANOPY_RADIUS_RATIO x height) at their trunks, for context
        trees = report["trees_gdf"]
        trees.geometry.buffer(CANOPY_RADIUS_RATIO * trees["height"]).plot(ax=ax, color="#3f8f3f", edgecolor="none", alpha=0.45, zorder=2.5)
    if not report["buildings_gdf"].empty:
        report["buildings_gdf"].plot(ax=ax, color="#c7c7c7", edgecolor="none", alpha=0.9, zorder=3)

    for i, (key, _, colour, width) in enumerate(ROUTES):
        ax.add_collection(LineCollection(_segments(report[f"{key}_route"]), linewidths=width, colors=colour, alpha=0.9, zorder=4 + i * 0.1))
    ax.scatter([fastest["start_point"].x], [fastest["start_point"].y], s=55, zorder=6, label="start", color="#44ce1b")
    ax.scatter([fastest["end_point"].x],   [fastest["end_point"].y],   s=55, zorder=6, label="end",   color="#e51f1f")

    ax.autoscale()
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.add_artist(ax.legend(loc="upper right"))  # start/end markers

    # route summaries, each with a line in its route's colour
    ax.legend(
        handles=[Line2D([], [], color=colour, lw=3.0) for _, _, colour, _ in reversed(ROUTES)],
        labels=[_summary(label, report, key) for key, label, _, _ in reversed(ROUTES)],
        title=f"Shadow time: {report['shadow_time'].strftime('%Y-%m-%d %H:%M %Z')}",
        loc="lower left", fontsize=9, title_fontsize=9, alignment="left", labelspacing=1.0,
        framealpha=0.8, edgecolor="none",
    )
    ax.set_title("Fastest, shade-aware, elevation, and nature routes")
    return fig, ax


def _summary(name: str, report: dict, key: str) -> str:
    route = report[f"{key}_route"]
    text = (f"{name}: {route['route_length_m']:.1f} m  |  {len(route['route_nodes'])} nodes  |  "
            f"{report[f'{key}_shade_pct']:.1f}% shade  |  {report[f'{key}_tree_pct']:.1f}% tree cover")
    if route["elevation_gain_m"] is not None:
        text += f"  |  +{route['elevation_gain_m']:.0f} m / -{route['elevation_loss_m']:.0f} m elevation"
    return text


def _segments(route: dict) -> list[np.ndarray]:
    return [np.asarray(e["geometry"].coords) for e in route["route_edges"] if e["geometry"] is not None]
