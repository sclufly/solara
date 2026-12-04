"""Shadow-aware walking routes for Toronto."""

from .config import BUILDINGS_PATH, NETWORK_NAME, ROUTES, TREES_PATH, WALKING_PATHS_DIR
from .geojson import report_to_geojson
from .graph import add_climb_cost, compute_shortest_route, load_graph_bundle, route_corridor_subgraph, to_network_point
from .plot import plot_shadow_route_report
from .shadows import (
    add_shaded_cost,
    load_buildings,
    load_trees,
    rasterize_shadows,
    route_shade_pct,
    select_buildings_and_shadows,
    select_display_trees,
    select_tree_canopies,
    select_trees_and_shadows,
    sun_direction,
)
from .load import load_data
from .report import compute_shadow_aware_route_report
