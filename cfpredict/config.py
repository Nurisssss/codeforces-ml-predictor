"""Project-wide paths and constants, kept in one place."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "problems.csv"
META_PATH = ROOT / "data" / "problems_meta.csv"   # all rated problems, no statements
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.2      # share of the recent contests held out for the final test
N_FOLDS = 5

# Ratings drift over the years, and the app rates new problems. So the test set and the
# cross-validation folds are drawn from recent contests only (id 1936 = February 2024);
# older contests are always training data.
RECENT_FROM = 1936
# Training weight halves every HALF_LIFE contest ids (~1.5 years): old problems still
# teach the model, recent ones count more.
HALF_LIFE = 300
MIN_STATEMENT_CHARS = 300   # shorter "statements" are stubs ("see the PDF")

MIN_RATING = 800
MAX_RATING = 3500
