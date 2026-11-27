"""Matplotlib visualisation for routes and shadow reports."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap


def plot_shadow_route_report(
    report: dict[str, object],
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot buildings, shadows, and both routes from a shadow route report."""
    buildings_gdf = report["buildings_gdf"]
    grid          = report["shadow_grid"]
    transform     = report["shadow_transform"]
    edges_gdf     = report["edges_gdf"]
    fastest_route = report["fastest_route"]
    shaded_route  = report["shaded_route"]

    fig, ax = _get_or_create_axes(ax)

    if grid is not None:
        # Draw the shadow grid itself (fast, and exactly what routing used) rather than
        # tens of thousands of individual shadow polygons. Sunny cells are transparent.
        height, width = grid.shape
        extent = (transform.c, transform.c + width * transform.a, transform.f + height * transform.e, transform.f)
        ax.imshow(
            np.ma.masked_equal(grid, 0), extent=extent, origin="upper",
            cmap=ListedColormap(["#0e326b"]), alpha=0.35, interpolation="nearest", zorder=1,
        )
    if isinstance(edges_gdf, gpd.GeoDataFrame) and not edges_gdf.empty:
        edges_gdf.plot(ax=ax, linewidths=1.0, color="#9c9c9c", edgecolor="none", alpha=0.6, zorder=2)
    if isinstance(buildings_gdf, gpd.GeoDataFrame) and not buildings_gdf.empty:
        buildings_gdf.plot(ax=ax, color="#c7c7c7", edgecolor="none", alpha=0.9, zorder=3)

    ax.add_collection(LineCollection(_route_segments(fastest_route), linewidths=2.0, colors="#f97316", alpha=0.8,  zorder=4))
    ax.add_collection(LineCollection(_route_segments(shaded_route),  linewidths=3.0, colors="#0891b2", alpha=0.95, zorder=5))

    _plot_endpoints(ax, fastest_route)

    ax.autoscale()
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.legend(loc="upper right")
    ax.set_title(
        f"Fastest: {fastest_route['route_length_m']:.1f} m  |  "
        f"Shade-aware: {shaded_route['route_length_m']:.1f} m"
    )
    return fig, ax


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _get_or_create_axes(ax: plt.Axes | None) -> tuple[plt.Figure, plt.Axes]:
    if ax is None:
        return plt.subplots(figsize=(12, 12))
    return ax.figure, ax


def _route_segments(route: dict) -> list[np.ndarray]:
    return [
        np.asarray(e["geometry"].coords)
        for e in route["route_edges"]
        if e.get("geometry") is not None and hasattr(e["geometry"], "coords")
    ]


def _plot_endpoints(ax: plt.Axes, route: dict) -> None:
    ax.scatter([route["start_point"].x], [route["start_point"].y], s=55, zorder=6, label="start", color="#44ce1b")
    ax.scatter([route["end_point"].x],   [route["end_point"].y],   s=55, zorder=6, label="end", color="#e51f1f")

