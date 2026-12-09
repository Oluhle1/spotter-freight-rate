"""Project-wide constants. Single place for the seed and paths."""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"

TRAIN_CSV = DATA / "train_test.csv"
VALID_CSV = DATA / "validation.csv"
TEMPLATE_CSV = DATA / "validation_predictions_template.csv"
DECEMBER_CSV = DATA / "december_chart_inputs.csv"

TARGET = "posted_rate"
