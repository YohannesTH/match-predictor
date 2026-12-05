"""Simulate a season 10,000 times from pre-season information only.

Usage: python scripts/simulate_season.py [start_year]     (default 2015, the Leicester season)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from predictor.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402
from predictor.data import load_matches, season_label  # noqa: E402
from predictor.simulate import actual_table, preseason_model, simulate_season  # noqa: E402


def main() -> None:
    season = int(sys.argv[1]) if len(sys.argv) > 1 else 2015
    matches = load_matches()
    model, fixtures = preseason_model(matches, season)
    sim = simulate_season(model, fixtures)
    table = sim.merge(actual_table(fixtures), on="team")
    table["points_error"] = table["actual_points"] - table["expected_points"]
    out = table.round(3)
    REPORTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS_DIR / f"simulation_{season_label(season)}.csv", index=False)
    print(out.to_string(index=False))

    t = table.sort_values("expected_points")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(t["team"], t["expected_points"], color="#7f8c8d", label="Pre-season expected points")
    ax.scatter(t["actual_points"], t["team"], color="#c0392b", zorder=3, label="Actual points")
    ax.set_xlabel("Points")
    ax.set_title(f"Premier League {season_label(season)}: pre-season model vs reality")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"simulation_{season_label(season)}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
