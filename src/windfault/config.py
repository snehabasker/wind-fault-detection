"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
ARTIFACTS = DATA / "artifacts"      # not versioned
REPORTS = ROOT / "reports"          # metrics and figures (versioned)
SEED = 42
