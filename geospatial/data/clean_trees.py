import pickle
import sys
from pathlib import Path

import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from routing.config import DATA_DIR, NETWORK_NAME, TREES_PATH, WALKING_PATHS_DIR

TREE_POINTS_PATH = DATA_DIR / "original-shapefiles" / "Tree Point" / "TOPO_TREE_WGS84.shp"
MAX_HEIGHT_M = 40.0


def main() -> None:
    with (WALKING_PATHS_DIR / f"{NETWORK_NAME}-walking-paths.pkl").open("rb") as f:
        crs = pickle.load(f).graph["crs"]

    trees = gpd.read_file(TREE_POINTS_PATH, columns=["DERIVED_HE"]).rename(columns={"DERIVED_HE": "height"})
    trees = trees[trees["height"] > 0]
    print(f"{len(trees)} trees; capping {int((trees['height'] > MAX_HEIGHT_M).sum())} above {MAX_HEIGHT_M:.0f} m")
    trees["height"] = trees["height"].clip(upper=MAX_HEIGHT_M)

    TREES_PATH.parent.mkdir(exist_ok=True)
    trees.to_crs(crs)[["height", "geometry"]].reset_index(drop=True).to_parquet(TREES_PATH)
    print(f"saved {TREES_PATH}")


if __name__ == "__main__":
    main()
