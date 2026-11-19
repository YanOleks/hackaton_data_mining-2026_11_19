"""Central configuration and domain constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
SUBMISSION_DIR = PROJECT_ROOT / "submission"

ID_COL = "dispute_id"
TARGET_COL = "won"
TIME_COL = "dispute_week"

RECOVERY_RATE = 0.20
FIGHT_COST = 6.0
BREAKEVEN_AMOUNT_USD = FIGHT_COST / RECOVERY_RATE

VALID_WEEK_MIN = 0
VALID_WEEK_MAX = 25
TRAIN_MAX_WEEK = 17
VAL_MAX_WEEK = 21
TEST_MAX_WEEK = 25

RANDOM_STATE = 42
DIRTY_MISSING_TOKENS = ("-", "?")
