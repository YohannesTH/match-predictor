"""Simulate seasons from pre-season information only.

Usage:
  python scripts/simulate_season.py [start_year] [n_sims]
  python scripts/simulate_season.py --validate [n_sims]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from predictor.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402
from predictor.data import load_matches, season_label  # noqa: E402
from predictor.simulate import (  # noqa: E402
    actual_table, calibration_summary, preseason_model, simulation_event_frame,
    simulate_season,
)

TEST_SEASONS = range(2010, 2020)


def _plot_calibration(events: pd.DataFrame, output: Path) -> None:
    bins = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
    for ax, (label, probability, observed) in zip(
        axes,
        [("Title", "p_title", "actual_title"),
         ("Top four", "p_top4", "actual_top4"),
         ("Relegation", "p_relegation", "actual_relegation")],
    ):
        work = events.copy()
        work["bin"] = pd.cut(work[probability], bins=bins, include_lowest=True)
        grouped = work.groupby("bin", observed=False).agg(
            predicted=(probability, "mean"), observed=(observed, "mean"), count=(observed, "size")
        ).query("count > 0")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.plot(grouped["predicted"], grouped["observed"], "o-", label="Simulation")
        ax.set_title(label)
        ax.set_xlabel("Predicted probability")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed frequency")
    axes[-1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Pre-season simulation calibration, 2010–11 to 2019–20")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    matches = load_matches()
    validate = len(sys.argv) > 1 and sys.argv[1] == "--validate"
    if validate:
        n_sims = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
        events = []
        season_rows = []
        for season in TEST_SEASONS:
            model, fixtures = preseason_model(matches, season)
            sim = simulate_season(model, fixtures, n_sims=n_sims, seed=42 + season)
            actual = actual_table(fixtures)
            event_frame = simulation_event_frame(sim, actual, season)
            events.append(event_frame)
            champion = event_frame.loc[event_frame["actual_title"] == 1].iloc[0]
            top4 = event_frame[event_frame["actual_top4"] == 1]
            relegated = event_frame[event_frame["actual_relegation"] == 1]
            season_rows.append({
                "season": season,
                "actual_champion": champion["team"],
                "p_title_actual": champion["p_title"],
                "mean_p_top4_actual": top4["p_top4"].mean(),
                "mean_p_relegation_actual": relegated["p_relegation"].mean(),
            })
            print(f"validated {season}-{str(season + 1)[-2:]} ({len(fixtures)} fixtures)", flush=True)

        all_events = pd.concat(events, ignore_index=True)
        REPORTS_DIR.mkdir(exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(season_rows).round(4).to_csv(REPORTS_DIR / "simulation_validation.csv", index=False)
        calibration_summary(all_events).round(4).to_csv(REPORTS_DIR / "simulation_calibration.csv", index=False)
        _plot_calibration(all_events, FIGURES_DIR / "simulation_calibration.png")
        print("\nCalibration summary:")
        print(calibration_summary(all_events).round(4).to_string(index=False))
        return

    season = int(sys.argv[1]) if len(sys.argv) > 1 else 2015
    n_sims = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
    model, fixtures = preseason_model(matches, season)
    sim = simulate_season(model, fixtures, n_sims=n_sims)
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
