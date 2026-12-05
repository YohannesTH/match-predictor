"""Download Premier League bookmaker odds on a machine with internet access."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from predictor.config import FIRST_TEST_SEASON, LAST_SEASON  # noqa: E402
from predictor.odds import download_odds  # noqa: E402


if __name__ == "__main__":
    odds = download_odds(FIRST_TEST_SEASON, LAST_SEASON)
    print(f"saved {len(odds)} odds rows")
