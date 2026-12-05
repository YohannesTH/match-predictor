"""Paths and global settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
XG_DIR = ROOT / "data" / "xg"
XG_MATCHES_PATH = XG_DIR / "matches.csv"
ODDS_DIR = ROOT / "data" / "odds"

BASE_URL = "https://raw.githubusercontent.com/footballcsv/england/master"
FIRST_SEASON = 2000   # season 2000-01
LAST_SEASON = 2019    # season 2019-20 (2020-21 has no results in the open dataset)
FIRST_TEST_SEASON = 2010  # walk-forward evaluation starts here

OUTCOMES = ["H", "D", "A"]  # ordered: home win, draw, away win
