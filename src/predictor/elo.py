"""Elo ratings for football, converted to home/draw/away probabilities.

Expected score for the home side:  E = 1 / (1 + 10^(-(R_home + h - R_away) / 400))
Update after a match:              R <- R + K * G * (S - E)
where S is 1 / 0.5 / 0 for win / draw / loss and G scales with the goal margin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import OUTCOMES

INITIAL = 1500.0
PROMOTED_START = 1400.0   # teams entering the dataset are usually weaker than average
K_FACTOR = 20.0
HOME_ADVANTAGE = 60.0
SEASON_REGRESSION = 0.25  # pull ratings 25% toward the mean at each new season


def expected_score(r_home: float, r_away: float, home_adv: float = HOME_ADVANTAGE) -> float:
    return 1.0 / (1.0 + 10 ** (-(r_home + home_adv - r_away) / 400.0))


def goal_margin_multiplier(goal_diff: int) -> float:
    """Bigger wins move ratings more, with diminishing returns (World Football Elo style)."""
    g = abs(goal_diff)
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11 + g) / 8.0


def compute_elo_features(matches: pd.DataFrame, k_factor: float = K_FACTOR,
                          home_advantage: float = HOME_ADVANTAGE,
                          season_regression: float = SEASON_REGRESSION) -> pd.DataFrame:
    """Walk through matches in date order and record PRE-match ratings (no leakage)."""
    ratings: dict[str, float] = {}
    rows = []
    last_season = None
    first_season = matches["season"].iloc[0]
    for m in matches.itertuples(index=False):
        if m.season != last_season and last_season is not None:
            mean = np.mean(list(ratings.values()))
            ratings = {t: r + season_regression * (mean - r) for t, r in ratings.items()}
        last_season = m.season

        # Everyone starts level in the first season; later newcomers are promoted sides.
        start = INITIAL if m.season == first_season else PROMOTED_START
        r_h = ratings.setdefault(m.home, start)
        r_a = ratings.setdefault(m.away, start)
        rows.append((r_h, r_a))

        e_h = expected_score(r_h, r_a, home_advantage)
        s_h = 1.0 if m.home_goals > m.away_goals else 0.5 if m.home_goals == m.away_goals else 0.0
        delta = k_factor * goal_margin_multiplier(m.home_goals - m.away_goals) * (s_h - e_h)
        ratings[m.home] = r_h + delta
        ratings[m.away] = r_a - delta

    out = pd.DataFrame(rows, columns=["elo_home", "elo_away"], index=matches.index)
    out["elo_diff"] = out["elo_home"] + home_advantage - out["elo_away"]
    return out


class EloModel:
    """Multinomial logistic regression mapping the Elo difference to H/D/A probabilities."""

    def __init__(self) -> None:
        self.clf = LogisticRegression(max_iter=1000)

    def fit(self, elo_diff: np.ndarray, result: pd.Series) -> "EloModel":
        self.clf.fit(np.asarray(elo_diff).reshape(-1, 1) / 100.0, result)
        return self

    def predict_proba(self, elo_diff: np.ndarray) -> np.ndarray:
        proba = self.clf.predict_proba(np.asarray(elo_diff).reshape(-1, 1) / 100.0)
        order = [list(self.clf.classes_).index(o) for o in OUTCOMES]
        return proba[:, order]
