"""Central place for project paths and global constants (no machine-specific absolute paths)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_FLIGHTS = DATA_DIR / "raw" / "flights"
RAW_TRAINS = DATA_DIR / "raw" / "trains"
PROCESSED = DATA_DIR / "processed"
METADATA = DATA_DIR / "metadata"

MODELS_DIR = PROJECT_ROOT / "models" / "v3"
RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
EXPERIMENTS = RESULTS / "experiments"

RANDOM_STATE = 42

# ----- temporal protocol (documented in notebooks 02 / 03) ------------------------------------
# Flights (MFDD / BTS): train on 2022, validate on 2023, test on 2024
FLIGHT_SPLITS = {"train": [2022], "val": [2023], "test": [2024]}
# Trains (Rijden de Treinen / NS network): train on 2023, validate on 2024, test on Jan-Aug 2025
TRAIN_SPLITS = {"train": ["2023"], "val": ["2024"], "test": ["2025"]}


def ensure_dirs():
    for p in (PROCESSED, METADATA, MODELS_DIR, FIGURES, METRICS, EXPERIMENTS):
        p.mkdir(parents=True, exist_ok=True)


def find_project_root(start=None):
    """Return the project root whether a notebook is launched from notebooks/ or from the root."""
    p = Path(start or Path.cwd()).resolve()
    for cand in [p, *p.parents]:
        if (cand / "src" / "utils" / "paths.py").exists():
            return cand
    raise FileNotFoundError("Project root not found - open the notebook from the Transport_Delay_Prediction folder")
