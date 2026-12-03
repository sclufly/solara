"""Load the datasets that are read once and reused for every route."""

from .config import BUILDINGS_PATH, TREES_PATH
from .graph import load_graph_bundle
from .shadows import load_buildings, load_trees


def load_data():
    graph, edges_gdf, routing_index = load_graph_bundle()
    buildings_gdf = load_buildings(BUILDINGS_PATH)
    trees_gdf = load_trees(TREES_PATH)
    return graph, edges_gdf, routing_index, buildings_gdf, trees_gdf
