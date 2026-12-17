from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = BASE_DIR / "train.csv"

APP_DIR = Path(__file__).resolve().parent

TEMPLATES_DIR = APP_DIR / "templates"


LOUVAIN_MAX_TRACKS = 20000
LOUVAIN_K_NEIGHBORS = 8