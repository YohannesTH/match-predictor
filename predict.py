"""Predict one fixture from the fitted historical Dixon-Coles model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from predictor.data import load_matches  # noqa: E402
from predictor.dixon_coles import DixonColes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a Premier League fixture")
    parser.add_argument("home", help="home team, for example Arsenal")
    parser.add_argument("away", help="away team, for example Chelsea")
    args = parser.parse_args()

    matches = load_matches()
    model = DixonColes().fit(matches, as_of=matches["date"].max())
    probabilities = model.predict_proba(args.home, args.away)
    home_goals, away_goals = model.expected_goals(args.home, args.away)
    print(f"{args.home} vs {args.away}")
    print(f"  Home win: {probabilities[0]:.1%}")
    print(f"  Draw:     {probabilities[1]:.1%}")
    print(f"  Away win: {probabilities[2]:.1%}")
    print(f"  Expected goals: {home_goals:.2f} - {away_goals:.2f}")


if __name__ == "__main__":
    main()
