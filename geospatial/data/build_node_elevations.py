"""
One-time: estimate ground elevation (m above sea level) for every walking-network node
and save it next to the graph bundle.
"""

import pickle
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from routing.config import BUILDINGS_PATH, DATA_DIR, NETWORK_NAME, WALKING_PATHS_DIR

TREE_POINTS_PATH = DATA_DIR / "original-shapefiles" / "Tree Point" / "TOPO_TREE_WGS84.shp"
OUTPUT_PATH = WALKING_PATHS_DIR / f"{NETWORK_NAME}-node-elevations.parquet"
K_NEAREST = 12
PERCENTILE = 25
MAX_DISTANCE_M = 150.0


def main() -> None:
    with (WALKING_PATHS_DIR / f"{NETWORK_NAME}-walking-paths.pkl").open("rb") as f:
        graph = pickle.load(f)
    crs = graph.graph["crs"]

    trees = gpd.read_file(TREE_POINTS_PATH, columns=["ELEVATION"]).to_crs(crs)
    buildings = gpd.read_parquet(BUILDINGS_PATH, columns=["SURF_ELEV", "geometry"]).to_crs(crs)
    buildings = buildings[buildings["SURF_ELEV"].between(60, 250)].reset_index(drop=True)
    touching = buildings.sindex.query(buildings.geometry.values, predicate="intersects")
    lowest = pd.Series(buildings["SURF_ELEV"].to_numpy()[touching[1]]).groupby(touching[0]).min()
    buildings["SURF_ELEV"] = lowest.reindex(buildings.index).to_numpy()
    inside = buildings.sindex.query(buildings.geometry.values, predicate="within")
    buildings = buildings.drop(index=np.unique(inside[0][inside[0] != inside[1]]))
    ground = pd.concat([
        pd.DataFrame({"x": trees.geometry.x, "y": trees.geometry.y, "z": trees["ELEVATION"]}),
        pd.DataFrame({"x": buildings.geometry.centroid.x, "y": buildings.geometry.centroid.y, "z": buildings["SURF_ELEV"]}),
    ])
    ground = ground[ground["z"].between(60, 250)]  # Toronto is ~75-210 m; drops 0/blank values
    print(f"{len(ground)} ground points")

    node_ids = np.array(list(graph.nodes))
    node_xy = np.array([(graph.nodes[n]["x"], graph.nodes[n]["y"]) for n in node_ids])

    _, idx = cKDTree(ground[["x", "y"]].to_numpy()).query(node_xy, k=K_NEAREST, distance_upper_bound=MAX_DISTANCE_M)
    z = np.append(ground["z"].to_numpy(), np.nan)[idx]  # missing neighbours (idx == len) -> nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan rows (no ground point nearby) -> nan
        elevation = np.nanpercentile(z, PERCENTILE, axis=1)

    out = pd.DataFrame({"node": node_ids, "elevation_m": elevation})
    print(f"{out['elevation_m'].isna().sum()} of {len(out)} nodes have no ground point within {MAX_DISTANCE_M:.0f} m")
    out.to_parquet(OUTPUT_PATH, index=False)
    print(f"saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
