"""Project-wide paths and constants, kept in one place."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "problems.csv"
META_PATH = ROOT / "data" / "problems_meta.csv"   # all rated problems, no statements
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5

MIN_RATING = 800
MAX_RATING = 3500
