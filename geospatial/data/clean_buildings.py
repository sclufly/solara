import pickle
import sys
from pathlib import Path

import geopandas as gpd
import pybdshadow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from routing.config import BUILDINGS_PATH, DATA_DIR, NETWORK_NAME, WALKING_PATHS_DIR

MASSING_PATH = DATA_DIR / "original-shapefiles" / "3DMassingShapefile_2025_WGS84" / "3DMassingShapefile_2025_WGS84.shp"


def main() -> None:
    with (WALKING_PATHS_DIR / f"{NETWORK_NAME}-walking-paths.pkl").open("rb") as f:
        crs = pickle.load(f).graph["crs"]

    buildings = gpd.read_file(MASSING_PATH, columns=["MAX_HEIGHT", "AVG_HEIGHT", "SURF_ELEV"]).to_crs("EPSG:4326")
    buildings["height"] = buildings[["MAX_HEIGHT", "AVG_HEIGHT"]].max(axis=1)
    buildings = pybdshadow.bd_preprocess(buildings).set_crs("EPSG:4326", allow_override=True)
    buildings = buildings[buildings["height"] > 0]
    print(f"{len(buildings)} building parts")

    BUILDINGS_PATH.parent.mkdir(exist_ok=True)
    buildings.to_crs(crs)[["height", "SURF_ELEV", "geometry"]].reset_index(drop=True).to_parquet(BUILDINGS_PATH)
    print(f"saved {BUILDINGS_PATH}")


if __name__ == "__main__":
    main()
