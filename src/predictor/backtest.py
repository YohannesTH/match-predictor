"""Walk-forward backtest: every prediction uses only information available before kickoff."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FIRST_TEST_SEASON, OUTCOMES
from .dixon_coles import DixonColes
from .elo import EloModel, compute_elo_features
from .bivariate_poisson import BivariatePoisson
from .stacker import GradientBoostedStacker, build_context_features

TRAIN_WINDOW_DAYS = 3 * 365   # Dixon-Coles trains on the previous three years


def baseline_probs(train: pd.DataFrame, n: int) -> np.ndarray:
    """Predict the historical home/draw/away frequencies for every match."""
    freq = train["result"].value_counts(normalize=True).reindex(OUTCOMES).to_numpy()
    return np.tile(freq, (n, 1))


def month_blocks(season_matches: pd.DataFrame):
    """Split a season into calendar-month blocks (the model is refit before each)."""
    key = season_matches["date"].dt.to_period("M")
    for _, block in season_matches.groupby(key):
        yield block


def run_backtest(matches: pd.DataFrame, first_test: int = FIRST_TEST_SEASON,
                 verbose: bool = True, tune: bool = True,
                 tuning_report: str | None = None) -> pd.DataFrame:
    """Return the test matches with predicted probabilities from each model."""
    matches = matches.sort_values("date").reset_index(drop=True)
    if {"home_xg", "away_xg"}.issubset(matches.columns):
        if matches[["home_xg", "away_xg"]].isna().any().any():
            raise ValueError("xG is missing for one or more matches; complete the xG file before backtesting")
    test = matches[matches["season"] >= first_test].copy()

    models = ["Baseline (frequencies)", "Elo + logistic", "Dixon-Coles",
              "Bivariate Poisson", "Gradient-boosted stacker"]
    preds = {m: np.zeros((len(test), 3)) for m in models}
    pos = {i: k for k, i in enumerate(test.index)}
    tuning_rows = []
    context = build_context_features(matches)

    for season in sorted(test["season"].unique()):
        if tune:
            from .tuning import tune_for_season
            dc_params, elo_params, tuning = tune_for_season(matches, season)
            tuning_rows.append(tuning)
        else:
            from .dixon_coles import DEFAULT_RIDGE, DEFAULT_XI
            from .elo import HOME_ADVANTAGE, K_FACTOR
            dc_params = {"xi": DEFAULT_XI, "ridge": DEFAULT_RIDGE, "window_years": 3}
            elo_params = {"k_factor": K_FACTOR, "home_advantage": HOME_ADVANTAGE}
        elo = compute_elo_features(matches, **elo_params)
        season_idx = test.index[test["season"] == season]
        season_start = matches.loc[season_idx, "date"].min()
        past = matches[matches["date"] < season_start]

        rows = [pos[i] for i in season_idx]
        preds["Baseline (frequencies)"][rows] = baseline_probs(past, len(season_idx))

        elo_model = EloModel().fit(elo.loc[past.index, "elo_diff"], past["result"])
        preds["Elo + logistic"][rows] = elo_model.predict_proba(elo.loc[season_idx, "elo_diff"])

        stacker = GradientBoostedStacker().fit(
            context.loc[past.index], past["result"]
        )
        stacker_features = context.loc[season_idx].copy()
        stacker_features["elo_diff"] = elo.loc[season_idx, "elo_diff"].to_numpy()
        preds["Gradient-boosted stacker"][rows] = stacker.predict_proba(stacker_features)

        for block in month_blocks(matches.loc[season_idx]):
            block_start = block["date"].min()
            train = matches[(matches["date"] < block_start)
                            & (matches["date"] >= block_start - pd.Timedelta(days=dc_params["window_years"] * 365))]
            dc = DixonColes(xi=dc_params["xi"], ridge=dc_params["ridge"]).fit(train, as_of=block_start)
            bp = BivariatePoisson(xi=dc_params["xi"], ridge=dc_params["ridge"]).fit(train, as_of=block_start)
            for i, m in block.iterrows():
                preds["Dixon-Coles"][pos[i]] = dc.predict_proba(m["home"], m["away"])
                preds["Bivariate Poisson"][pos[i]] = bp.predict_proba(m["home"], m["away"])
        if verbose:
            print(f"  backtested season {season}-{str(season + 1)[-2:]}", flush=True)

    out = test.copy()
    for name, p in preds.items():
        for k, o in enumerate(OUTCOMES):
            out[f"{name}|{o}"] = p[:, k]
    if tuning_report and tuning_rows:
        pd.concat(tuning_rows, ignore_index=True).to_csv(tuning_report, index=False)
    return out


def get_probs(results: pd.DataFrame, model: str) -> np.ndarray:
    return results[[f"{model}|{o}" for o in OUTCOMES]].to_numpy()
