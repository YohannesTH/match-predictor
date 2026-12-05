"""Monte Carlo season simulation from a fitted Dixon-Coles model.

For every fixture we sample a scoreline from the model's joint distribution
P(home goals = i, away goals = j), then build the league table. Repeating this many
times turns match probabilities into title / top-four / relegation probabilities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import TRAIN_WINDOW_DAYS
from .dixon_coles import MAX_GOALS, DixonColes


def simulate_season(model: DixonColes, fixtures: pd.DataFrame, n_sims: int = 10_000,
                    seed: int = 42) -> pd.DataFrame:
    """Return per-team expected points and position probabilities over `n_sims` seasons."""
    rng = np.random.default_rng(seed)
    teams = sorted(set(fixtures["home"]) | set(fixtures["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    n_teams, side = len(teams), MAX_GOALS + 1

    points = np.zeros((n_sims, n_teams))
    gd = np.zeros((n_sims, n_teams))
    gf = np.zeros((n_sims, n_teams))

    for home, away in zip(fixtures["home"], fixtures["away"]):
        p = model.score_matrix(home, away).ravel()
        draw = rng.choice(side * side, size=n_sims, p=p)
        hg, ag = draw // side, draw % side
        h, a = idx[home], idx[away]
        points[:, h] += np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        points[:, a] += np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
        gd[:, h] += hg - ag
        gd[:, a] += ag - hg
        gf[:, h] += hg
        gf[:, a] += ag

    # Order by points, then goal difference, then goals scored.
    key = points * 1e6 + gd * 1e3 + gf
    ranks = (-key).argsort(axis=1).argsort(axis=1) + 1   # 1 = champion

    return pd.DataFrame({
        "team": teams,
        "expected_points": points.mean(axis=0),
        "p_title": (ranks == 1).mean(axis=0),
        "p_top4": (ranks <= 4).mean(axis=0),
        "p_relegation": (ranks > n_teams - 3).mean(axis=0),
    }).sort_values("expected_points", ascending=False).reset_index(drop=True)


def actual_table(season_matches: pd.DataFrame) -> pd.DataFrame:
    """The real final table (points, goal difference, goals for, position)."""
    rows = {}
    for m in season_matches.itertuples(index=False):
        for team, gf, ga in [(m.home, m.home_goals, m.away_goals), (m.away, m.away_goals, m.home_goals)]:
            r = rows.setdefault(team, {"points": 0, "gd": 0, "gf": 0})
            r["points"] += 3 if gf > ga else 1 if gf == ga else 0
            r["gd"] += gf - ga
            r["gf"] += gf
    table = pd.DataFrame(rows).T.rename_axis("team").reset_index()
    table = table.sort_values(["points", "gd", "gf"], ascending=False).reset_index(drop=True)
    table["actual_position"] = np.arange(1, len(table) + 1)
    return table.rename(columns={"points": "actual_points"})[["team", "actual_points", "actual_position"]]


def preseason_model(matches: pd.DataFrame, season: int) -> tuple[DixonColes, pd.DataFrame]:
    """Fit on data available before `season` kicks off; return the model and the fixtures."""
    fixtures = matches[matches["season"] == season]
    start = fixtures["date"].min()
    train = matches[(matches["date"] < start)
                    & (matches["date"] >= start - pd.Timedelta(days=TRAIN_WINDOW_DAYS))]
    return DixonColes().fit(train, as_of=start), fixtures


def simulation_event_frame(simulation: pd.DataFrame, actual: pd.DataFrame,
                           season: int) -> pd.DataFrame:
    """Join simulated event probabilities to actual title/top-four/relegation labels."""
    frame = simulation.merge(actual, on="team", validate="one_to_one").copy()
    frame["season"] = season
    frame["actual_title"] = (frame["actual_position"] == 1).astype(int)
    frame["actual_top4"] = (frame["actual_position"] <= 4).astype(int)
    frame["actual_relegation"] = (frame["actual_position"] > len(frame) - 3).astype(int)
    return frame


def calibration_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Return Brier/log-loss and observed-vs-predicted rates for simulation events."""
    rows = []
    for event, probability, observed in (
        ("title", "p_title", "actual_title"),
        ("top4", "p_top4", "actual_top4"),
        ("relegation", "p_relegation", "actual_relegation"),
    ):
        p = events[probability].to_numpy(dtype=float)
        y = events[observed].to_numpy(dtype=float)
        rows.append({
            "event": event,
            "n_team_seasons": len(events),
            "mean_predicted": p.mean(),
            "observed_rate": y.mean(),
            "brier": np.mean((p - y) ** 2),
            "log_loss": -np.mean(y * np.log(np.clip(p, 1e-12, 1))
                              + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))),
        })
    return pd.DataFrame(rows)
