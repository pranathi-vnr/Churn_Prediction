"""Shared settings for data generation, training and the web app."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("CHURN_DB", BASE_DIR / "data" / "churn.db"))
MODEL_PATH = Path(os.environ.get("CHURN_MODEL", BASE_DIR / "models" / "random_forest.joblib"))
SQL_DIR = BASE_DIR / "sql"

N_CUSTOMERS = 25_000
MONTHLY_CHURN = 0.07
SEED = 42

# Activity is simulated from FIRST_WEEK (a Monday) up to DATA_END (exclusive).
FIRST_WEEK = "2025-09-01"
DATA_END = "2026-12-01"

# Each date is the first day of a prediction month (the "cutoff").
LABELLED_MONTHS = [f"2025-12-01"] + [f"2026-{m:02d}-01" for m in range(1, 12)]
VALIDATION_MONTH = "2026-10-01"   # used only to choose the decision threshold
TEST_MONTH = "2026-11-01"         # never used for fitting or tuning
FORECAST_MONTH = "2026-12-01"     # outcomes not known yet

TOP_N = 500
RANDOM_DRAWS = 1000

# Risk levels, as multiples of the 7% average monthly churn.
HIGH_RISK = 0.35      # 5x average
MEDIUM_RISK = 0.14    # 2x average
