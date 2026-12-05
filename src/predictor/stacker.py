"""Leakage-safe match context features and a gradient-boosted outcome stacker."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


FEATURE_COLUMNS = [
    "rest_home", "rest_away", "form_home", "form_away",
    "promoted_home", "promoted_away", "rest_diff", "form_diff", "promoted_diff",
]


def build_context_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build features using only results strictly before each match."""
    ordered = matches.sort_values("date")
    seasons = sorted(ordered["season"].unique()) if "season" in ordered else []
    season_teams = {
        season: set(ordered.loc[ordered["season"] == season, "home"])
        | set(ordered.loc[ordered["season"] == season, "away"])
        for season in seasons
    }
    previous = {season: season_teams.get(seasons[i - 1], set()) if i else set()
                for i, season in enumerate(seasons)}
    last_date, points = {}, {}
    rows = {}
    for idx, match in ordered.iterrows():
        season = match.get("season")
        home, away = match["home"], match["away"]
        def rest(team):
            return min((match["date"] - last_date[team]).days, 60) if team in last_date else 30.0
        def form(team):
            return float(np.mean(points.get(team, [])[-5:])) if points.get(team) else 1.0
        promoted = previous.get(season, set())
        rh, ra = rest(home), rest(away)
        fh, fa = form(home), form(away)
        ph, pa = float(home not in promoted), float(away not in promoted)
        rows[idx] = {"rest_home": rh, "rest_away": ra, "form_home": fh, "form_away": fa,
                     "promoted_home": ph, "promoted_away": pa, "rest_diff": rh - ra,
                     "form_diff": fh - fa, "promoted_diff": ph - pa}
        hp, ap = (3, 0) if match["result"] == "H" else (1, 1) if match["result"] == "D" else (0, 3)
        points.setdefault(home, []).append(hp)
        points.setdefault(away, []).append(ap)
        last_date[home] = last_date[away] = match["date"]
    return pd.DataFrame.from_dict(rows, orient="index").reindex(matches.index)[FEATURE_COLUMNS]


class GradientBoostedStacker:
    """Multiclass gradient booster fitted on pre-match context."""

    def __init__(self):
        self.model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.04,
                                                    max_leaf_nodes=7, random_state=0)

    def fit(self, features: pd.DataFrame, outcomes: pd.Series):
        self.model.fit(features[FEATURE_COLUMNS], outcomes)
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        probabilities = self.model.predict_proba(features[FEATURE_COLUMNS])
        out = np.zeros((len(features), 3))
        for i, label in enumerate(self.model.classes_):
            out[:, {"H": 0, "D": 1, "A": 2}[label]] = probabilities[:, i]
        return out
