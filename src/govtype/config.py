"""Paths and experiment settings shared by every pipeline stage."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "government_type.csv.gz"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = ROOT / "docs" / "images"

SEED = 42
CV_FOLDS = 5
CALIBRATION_SIZE = 0.20
TEST_SIZE = 0.20

#: Conformal miscoverage: the true class is in the returned set ~90% of the time.
ALPHA = 0.10
