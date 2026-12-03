from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NETWORK_NAME            = "toronto"
WALKING_PATHS_DIR       = DATA_DIR / "walking-paths"
BUILDINGS_PATH          = DATA_DIR / "buildings" / "buildings.parquet"
TREES_PATH              = DATA_DIR / "trees" / "trees.parquet"
CANOPY_RADIUS_RATIO     = 0.25          # canopy radius = 0.25 x tree height (canopy ~half as wide as tall)
CANOPY_HEIGHT_RATIO     = 0.65          # canopy centre sits at 0.65 x tree height
LEAF_ON_MONTHS          = range(5, 11)  # May-October, trees cast no shade outside these months
SHADE_GRID_RESOLUTION_M = 0.5           # shadow grid cell size, streets are sampled at this spacing too
TREE_COVER_DISTANCE_M   = 10.0          # nature route: a street counts as tree-covered within this distance of a canopy edge
