"""Walk-forward backtest of all models; writes metrics, predictions and figures."""
# This legacy script remains available for the full research backtest.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from predictor.backtest import get_probs, run_backtest  # noqa: E402
from predictor.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402
from predictor.data import load_matches  # noqa: E402
from predictor.metrics import (  # noqa: E402
    one_hot, paired_bootstrap_diff, ranked_probability_score, summarize,
)

MODELS = ["Baseline (frequencies)", "Elo + logistic", "Dixon-Coles",
          "Bivariate Poisson", "Gradient-boosted stacker"]


def main() -> None:
    matches = load_matches()
    print(f"{len(matches)} matches loaded; running walk-forward backtest ...")
    REPORTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = run_backtest(matches, tuning_report=str(REPORTS_DIR / "hyperparameter_tuning.csv"))
    results.to_csv(REPORTS_DIR / "backtest_predictions.csv", index=False)

    obs = one_hot(results["result"])
    rows = [{"model": m, **summarize(get_probs(results, m), results["result"])} for m in MODELS]
    metrics = pd.DataFrame(rows).round(4)
    metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False)
    first, last = int(results["season"].min()), int(results["season"].max())
    print(f"\nTest matches: {len(results)} (seasons {first}-{str(first + 1)[-2:]} "
          f"to {last}-{str(last + 1)[-2:]})\n")
    print(metrics.to_string(index=False))

    # Is the difference real? Paired bootstrap over matches.
    rps = {m: ranked_probability_score(get_probs(results, m), obs) for m in MODELS}
    print("\nPaired bootstrap of RPS difference (negative = first model better):")
    comps = [("Dixon-Coles", "Baseline (frequencies)"), ("Bivariate Poisson", "Baseline (frequencies)"),
             ("Gradient-boosted stacker", "Baseline (frequencies)"), ("Dixon-Coles", "Elo + logistic")]
    diff_rows = []
    for a, b in comps:
        d, lo, hi = paired_bootstrap_diff(rps[a], rps[b])
        diff_rows.append({"a": a, "b": b, "mean_diff": round(d, 5), "ci_low": round(lo, 5),
                          "ci_high": round(hi, 5)})
        print(f"  {a} - {b}: {d:+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]")
    pd.DataFrame(diff_rows).to_csv(REPORTS_DIR / "rps_differences.csv", index=False)

    # Calibration of P(home win)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    y_home = (results["result"] == "H").astype(int)
    for m in MODELS[1:]:
        frac, pred = calibration_curve(y_home, get_probs(results, m)[:, 0], n_bins=8, strategy="quantile")
        ax.plot(pred, frac, marker="o", label=m)
    ax.set_xlabel("Predicted P(home win)")
    ax.set_ylabel("Observed home-win rate")
    ax.set_title("Calibration, out-of-sample")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_home_win.png", dpi=150)
    plt.close(fig)

    # Draw calibration is reported separately because a good average draw rate
    # can still conceal systematic under- or over-confidence.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    y_draw = (results["result"] == "D").astype(int)
    draw_rows = []
    for m in MODELS[1:]:
        frac, pred = calibration_curve(y_draw, get_probs(results, m)[:, 1], n_bins=8, strategy="quantile")
        ax.plot(pred, frac, marker="o", label=m)
        for bin_no, (expected, observed) in enumerate(zip(pred, frac), start=1):
            draw_rows.append({"model": m, "bin": bin_no, "predicted_draw": expected,
                              "observed_draw": observed})
    ax.set_xlabel("Predicted P(draw)")
    ax.set_ylabel("Observed draw rate")
    ax.set_title("Draw calibration, out-of-sample")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_draw.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(draw_rows).to_csv(REPORTS_DIR / "draw_calibration.csv", index=False)

    # RPS by season
    by_season = pd.DataFrame({m: pd.Series(rps[m], index=results.index) for m in MODELS})
    by_season["season"] = results["season"]
    season_rps = by_season.groupby("season").mean()
    season_rps.round(4).to_csv(REPORTS_DIR / "rps_by_season.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in MODELS:
        ax.plot(season_rps.index, season_rps[m], marker="o", label=m)
    ax.set_xlabel("Season (start year)")
    ax.set_ylabel("Mean RPS (lower is better)")
    ax.set_title("Ranked probability score by season")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rps_by_season.png", dpi=150)
    plt.close(fig)

    tuning = pd.read_csv(REPORTS_DIR / "hyperparameter_tuning.csv")
    dc_tuning = tuning[tuning["model"] == "Dixon-Coles"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for season, group in dc_tuning.groupby("outer_season"):
        # Each line is a fixed ridge/window candidate, showing the xi profile.
        for (ridge, window), candidate in group.groupby(["ridge", "window_years"]):
            candidate = candidate.sort_values("xi")
            ax.plot(candidate["xi"], candidate["rps"], marker="o", alpha=0.35,
                    label=f"{season}, ridge={ridge}, window={window}y")
    ax.set_xlabel("ξ (time-decay rate)")
    ax.set_ylabel("Inner-validation RPS (lower is better)")
    ax.set_title("Nested tuning: Dixon–Coles RPS against ξ")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rps_against_xi.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
