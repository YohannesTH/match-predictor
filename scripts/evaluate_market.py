"""Compare walk-forward forecasts with football-data.co.uk market probabilities."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from predictor.config import ODDS_DIR, REPORTS_DIR
from predictor.data import load_matches
from predictor.metrics import one_hot, ranked_probability_score, summarize
from predictor.odds import blend, clean_odds_team_name


def main() -> None:
    predictions = pd.read_csv(REPORTS_DIR / "backtest_predictions.csv", parse_dates=["date"])
    odds = pd.read_csv(ODDS_DIR / "football_data.csv", parse_dates=["date"])
    odds["home"] = odds["home"].map(clean_odds_team_name)
    odds["away"] = odds["away"].map(clean_odds_team_name)
    keys = ["date", "home", "away"]
    results = predictions.merge(odds[keys + [c for c in odds if c.startswith("market_")]],
                                on=keys, how="inner", validate="one_to_one")
    obs = one_hot(results["result"])
    dc = results[["Dixon-Coles|H", "Dixon-Coles|D", "Dixon-Coles|A"]].to_numpy()
    market = results[["market_shin|H", "market_shin|D", "market_shin|A"]].to_numpy()
    rows = [
        {"model": "Dixon-Coles", **summarize(dc, results["result"])},
        {"model": "Market (normalized)", **summarize(results[["market_normalized|H", "market_normalized|D", "market_normalized|A"]].to_numpy(), results["result"])},
        {"model": "Market (Shin)", **summarize(market, results["result"])},
    ]
    for weight in (0.25, 0.5, 0.75):
        rows.append({"model": f"Dixon-Coles + Shin ({weight:.0%} market)",
                     **summarize(blend(dc, market, weight), results["result"])})
    report = pd.DataFrame(rows).round(4)
    report.to_csv(REPORTS_DIR / "market_benchmark.csv", index=False)
    print(f"Matched {len(results)} test matches")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
