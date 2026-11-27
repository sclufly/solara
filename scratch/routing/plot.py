"""Matplotlib plot of a shadow route report."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap


def plot_shadow_route_report(report: dict) -> tuple[plt.Figure, plt.Axes]:
    """Plot shadows, streets, buildings, and both routes."""
    fig, ax = plt.subplots(figsize=(12, 12))
    fastest, shaded = report["fastest_route"], report["shaded_route"]

    grid, transform = report["shadow_grid"], report["shadow_transform"]
    if grid is not None:
        # draw the shadow grid routing used
        h, w = grid.shape
        extent = (transform.c, transform.c + w * transform.a, transform.f + h * transform.e, transform.f)
        ax.imshow(np.ma.masked_equal(grid, 0), extent=extent, cmap=ListedColormap(["#0e326b"]),
                  alpha=0.35, interpolation="nearest", zorder=1)

    if not report["edges_gdf"].empty:
        report["edges_gdf"].plot(ax=ax, linewidths=1.0, color="#9c9c9c", alpha=0.6, zorder=2)
    if not report["buildings_gdf"].empty:
        report["buildings_gdf"].plot(ax=ax, color="#c7c7c7", edgecolor="none", alpha=0.9, zorder=3)

    ax.add_collection(LineCollection(_segments(fastest), linewidths=2.0, colors="#f97316", alpha=0.8,  zorder=4))
    ax.add_collection(LineCollection(_segments(shaded),  linewidths=3.0, colors="#0891b2", alpha=0.95, zorder=5))
    ax.scatter([fastest["start_point"].x], [fastest["start_point"].y], s=55, zorder=6, label="start", color="#44ce1b")
    ax.scatter([fastest["end_point"].x],   [fastest["end_point"].y],   s=55, zorder=6, label="end",   color="#e51f1f")

    ax.autoscale()
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.legend(loc="upper right")
    ax.set_title(f"Fastest: {fastest['route_length_m']:.1f} m  |  Shade-aware: {shaded['route_length_m']:.1f} m")
    return fig, ax


def _segments(route: dict) -> list[np.ndarray]:
    return [np.asarray(e["geometry"].coords) for e in route["route_edges"] if e["geometry"] is not None]
