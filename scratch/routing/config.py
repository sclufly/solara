from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NETWORK_NAME      = "toronto"
WALKING_PATHS_DIR = DATA_DIR / "walking-paths"
BUILDINGS_PATH    = DATA_DIR / "buildings" / "buildings.gpkg"
