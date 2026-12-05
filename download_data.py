"""Download every season of Premier League results into data/raw/ (cached)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from predictor.config import FIRST_SEASON, LAST_SEASON  # noqa: E402
from predictor.data import load_season, season_label  # noqa: E402


def main() -> None:
    for year in range(FIRST_SEASON, LAST_SEASON + 1):
        df = load_season(year)
        print(f"{season_label(year)}: {len(df)} matches, {df['home'].nunique()} teams")


if __name__ == "__main__":
    main()
