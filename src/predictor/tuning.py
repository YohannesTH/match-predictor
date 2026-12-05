"""Nested walk-forward selection of model hyperparameters.

The outer test season is never used for tuning.  For each outer season, the
last two seasons available before it are inner validation folds; each fold is
predicted month by month using only matches before that month.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from .backtest import TRAIN_WINDOW_DAYS, month_blocks
from .config import OUTCOMES
from .dixon_coles import DEFAULT_RIDGE, DEFAULT_XI, DixonColes
from .elo import HOME_ADVANTAGE, K_FACTOR, EloModel, compute_elo_features
from .metrics import one_hot, ranked_probability_score

DC_GRID = {
    "xi": (0.0010, DEFAULT_XI, 0.0030),
    "ridge": (0.1, DEFAULT_RIDGE, 1.0),
    "window_years": (2, 3, 4),
}
ELO_GRID = {
    "k_factor": (10.0, K_FACTOR, 30.0),
    "home_advantage": (40.0, HOME_ADVANTAGE, 80.0),
}
INNER_FOLDS = 2


def _score(predictions: list[np.ndarray], results: list[str]) -> float:
    probs = np.vstack(predictions)
    obs = one_hot(pd.Series(results))
    return float(ranked_probability_score(probs, obs).mean())


def _validation_seasons(matches: pd.DataFrame, outer_season: int) -> list[int]:
    seasons = sorted(matches.loc[matches["season"] < outer_season, "season"].unique())
    return seasons[-INNER_FOLDS:]


def _score_dc(matches: pd.DataFrame, validation_seasons: list[int], xi: float,
              ridge: float, window_years: int) -> float:
    predictions, results = [], []
    window = pd.Timedelta(days=window_years * 365)
    for season in validation_seasons:
        season_matches = matches[matches["season"] == season]
        for block in month_blocks(season_matches):
            block_start = block["date"].min()
            train = matches[(matches["date"] < block_start)
                            & (matches["date"] >= block_start - window)]
            if train.empty:
                continue
            model = DixonColes(xi=xi, ridge=ridge).fit(train, as_of=block_start)
            predictions.extend(model.predict_proba(m["home"], m["away"]) for _, m in block.iterrows())
            results.extend(block["result"].tolist())
    return _score(predictions, results)


def _score_elo(matches: pd.DataFrame, validation_seasons: list[int], k_factor: float,
               home_advantage: float) -> float:
    features = compute_elo_features(matches, k_factor=k_factor, home_advantage=home_advantage)
    predictions, results = [], []
    for season in validation_seasons:
        validation = matches[matches["season"] == season]
        train = matches[matches["season"] < season]
        if train.empty or validation.empty:
            continue
        model = EloModel().fit(features.loc[train.index, "elo_diff"], train["result"])
        predictions.extend(model.predict_proba(features.loc[validation.index, "elo_diff"]))
        results.extend(validation["result"].tolist())
    return _score(predictions, results)


def tune_for_season(matches: pd.DataFrame, outer_season: int) -> tuple[dict, dict, pd.DataFrame]:
    """Select DC and Elo parameters using only inner folds before ``outer_season``."""
    folds = _validation_seasons(matches, outer_season)
    if not folds:
        return {"xi": DEFAULT_XI, "ridge": DEFAULT_RIDGE, "window_years": 3}, \
            {"k_factor": K_FACTOR, "home_advantage": HOME_ADVANTAGE}, pd.DataFrame()

    rows = []
    dc_candidates = [dict(zip(DC_GRID, values)) for values in product(*DC_GRID.values())]
    dc_scores = []
    for params in dc_candidates:
        score = _score_dc(matches, folds, **params)
        dc_scores.append(score)
        rows.append({"outer_season": outer_season, "model": "Dixon-Coles", **params, "rps": score})
    best_dc = dc_candidates[int(np.argmin(dc_scores))]

    elo_candidates = [dict(zip(ELO_GRID, values)) for values in product(*ELO_GRID.values())]
    elo_scores = []
    for params in elo_candidates:
        score = _score_elo(matches, folds, **params)
        elo_scores.append(score)
        rows.append({"outer_season": outer_season, "model": "Elo", **params, "rps": score})
    best_elo = elo_candidates[int(np.argmin(elo_scores))]
    report = pd.DataFrame(rows)
    report["selected"] = False
    for model, params in (("Dixon-Coles", best_dc), ("Elo", best_elo)):
        mask = report["model"].eq(model)
        for key, value in params.items():
            mask &= report[key].eq(value)
        report.loc[mask, "selected"] = True
    return best_dc, best_elo, report
