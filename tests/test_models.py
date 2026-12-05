"""Unit tests for data cleaning, Elo, Dixon-Coles, metrics and simulation. Run: pytest"""
import math

import numpy as np
import pandas as pd

from predictor.data import clean_team_name, parse_raw, season_label, season_url
from predictor.dixon_coles import DixonColes, tau
from predictor.elo import compute_elo_features, expected_score, goal_margin_multiplier
from predictor.tuning import tune_for_season
from predictor.metrics import log_loss, one_hot, paired_bootstrap_diff, ranked_probability_score
from predictor.simulate import actual_table, simulate_season
from predictor.bivariate_poisson import BivariatePoisson
from predictor.stacker import GradientBoostedStacker, build_context_features
from predictor.odds import blend, clean_odds_team_name, implied_probabilities


# ---------- data ----------
def test_clean_team_name():
    assert clean_team_name("Manchester United FC") == "Manchester United"
    assert clean_team_name("AFC Bournemouth") == "Bournemouth"
    assert clean_team_name("Arsenal") == "Arsenal"


def test_season_helpers():
    assert season_label(2015) == "2015-16"
    assert season_label(1999) == "1999-00"
    assert season_url(2015).endswith("2010s/2015-16/eng.1.csv")


def test_parse_raw_builds_results():
    raw = pd.DataFrame({
        "Round": [1, 1], "Date": ["Sat Aug 8 2015", "Sun Aug 9 2015"],
        "Team 1": ["Arsenal FC", "AFC Bournemouth"], "FT": ["2-1", None],
        "Team 2": ["Chelsea FC", "Everton FC"],
    })
    df = parse_raw(raw, 2015)
    assert len(df) == 1                      # the unplayed match is dropped
    assert df.loc[0, "result"] == "H"
    assert df.loc[0, "home"] == "Arsenal"


# ---------- Elo ----------
def test_expected_score_equal_teams_no_home_advantage_is_half():
    assert math.isclose(expected_score(1500, 1500, home_adv=0), 0.5)


def test_expected_score_increases_with_rating_gap():
    assert expected_score(1700, 1500) > expected_score(1600, 1500)


def test_goal_margin_multiplier_is_monotone():
    assert goal_margin_multiplier(1) < goal_margin_multiplier(2) < goal_margin_multiplier(4)


def _toy_matches():
    return pd.DataFrame({
        "season": [2000, 2000], "date": pd.to_datetime(["2000-08-01", "2000-08-08"]),
        "home": ["A", "A"], "away": ["B", "B"],
        "home_goals": [3, 0], "away_goals": [0, 0], "result": ["H", "D"],
    })


def test_elo_features_use_pre_match_ratings_only():
    feats = compute_elo_features(_toy_matches())
    assert feats.loc[0, "elo_home"] == feats.loc[0, "elo_away"]   # nothing known yet
    assert feats.loc[1, "elo_home"] > feats.loc[1, "elo_away"]    # A gained from the 3-0 win


def test_elo_features_accept_tunable_parameters():
    default = compute_elo_features(_toy_matches())
    tuned = compute_elo_features(_toy_matches(), k_factor=40, home_advantage=0)
    assert not np.allclose(default["elo_diff"], tuned["elo_diff"])


# ---------- Dixon-Coles ----------
def test_tau_is_one_for_high_scores():
    assert float(tau(3, 2, 1.4, 1.1, -0.1)) == 1.0


def test_tau_adjusts_low_scores():
    assert float(tau(0, 0, 1.4, 1.1, -0.1)) != 1.0
    assert math.isclose(float(tau(1, 1, 1.4, 1.1, -0.1)), 1.1)   # 1 - rho


def _synthetic_league(seed=0, n_rounds=12):
    """Team S is strong, W is weak, M1/M2 are average; goals are drawn from a Poisson model."""
    rng = np.random.default_rng(seed)
    strength = {"S": 0.5, "M1": 0.0, "M2": 0.0, "W": -0.5}
    rows, day = [], pd.Timestamp("2018-08-01")
    for _ in range(n_rounds):
        for h in strength:
            for a in strength:
                if h == a:
                    continue
                lam = math.exp(0.25 + strength[h] - strength[a])
                mu = math.exp(strength[a] - strength[h])
                rows.append((day, h, a, rng.poisson(lam), rng.poisson(mu)))
                day += pd.Timedelta(days=1)
    return pd.DataFrame(rows, columns=["date", "home", "away", "home_goals", "away_goals"])


def test_dixon_coles_recovers_team_ordering_and_home_advantage():
    df = _synthetic_league()
    m = DixonColes(xi=0.0).fit(df)
    strength = {t: m.attack_[t] + m.defence_[t] for t in m.teams_}
    assert strength["S"] > strength["M1"] > strength["W"]
    assert m.gamma_ > 0


def test_dixon_coles_probabilities_are_valid():
    m = DixonColes(xi=0.0).fit(_synthetic_league())
    mat = m.score_matrix("S", "W")
    assert math.isclose(mat.sum(), 1.0, rel_tol=1e-9)
    p = m.predict_proba("S", "W")
    assert math.isclose(p.sum(), 1.0, rel_tol=1e-9)
    assert p[0] > p[2]                       # the strong home side is favoured
    assert m.predict_proba("S", "W")[0] > m.predict_proba("W", "S")[0]


def test_dixon_coles_uses_xg_when_available():
    df = _synthetic_league()
    df["home_xg"] = df["home_goals"] * 0.25 + 0.4
    df["away_xg"] = df["away_goals"] * 0.25 + 0.2
    xg_model = DixonColes(xi=0.0).fit(df)
    goal_model = DixonColes(xi=0.0).fit(df.drop(columns=["home_xg", "away_xg"]))
    assert xg_model.expected_goals("S", "W") != goal_model.expected_goals("S", "W")


def test_bivariate_poisson_probabilities_are_valid():
    model = BivariatePoisson(xi=0.0).fit(_synthetic_league())
    assert model.common_ >= 0
    assert math.isclose(model.score_matrix("S", "W").sum(), 1.0, rel_tol=1e-9)
    assert math.isclose(model.predict_proba("S", "W").sum(), 1.0, rel_tol=1e-9)


def test_market_probabilities_remove_overround():
    odds = np.array([2.0, 3.5, 4.0])
    for method in ("normalized", "shin"):
        p = implied_probabilities(odds, method)
        assert math.isclose(p.sum(), 1.0, rel_tol=1e-9)
        assert np.all(p > 0)


def test_market_blend_is_convex():
    model = np.array([[0.6, 0.2, 0.2]])
    market = np.array([[0.5, 0.3, 0.2]])
    assert np.allclose(blend(model, market, 0.5), [[0.55, 0.25, 0.2]])


def test_odds_team_aliases_match_results_dataset():
    assert clean_odds_team_name("Man United") == "Manchester United"
    assert clean_odds_team_name("Wolves") == "Wolverhampton Wanderers"


def test_nested_tuning_uses_only_prior_seasons():
    rows = []
    for season in range(2000, 2005):
        for month in (8, 9):
            date = pd.Timestamp(season, month, 1)
            rows.extend([
                (season, date, "A", "B", 2, 0, "H"),
                (season, date + pd.Timedelta(days=1), "B", "A", 0, 1, "A"),
                (season, date + pd.Timedelta(days=2), "A", "B", 0, 0, "D"),
            ])
    matches = pd.DataFrame(rows, columns=["season", "date", "home", "away",
                                          "home_goals", "away_goals", "result"])
    _, _, report = tune_for_season(matches, outer_season=2004)
    assert not report.empty
    assert report["outer_season"].eq(2004).all()


def test_unseen_team_gets_default_ratings():
    m = DixonColes(xi=0.0).fit(_synthetic_league())
    lam, mu = m.expected_goals("NewTeam", "M1")
    assert lam > 0 and mu > 0


# ---------- metrics ----------
def test_rps_perfect_prediction_is_zero():
    obs = one_hot(pd.Series(["H"]))
    assert ranked_probability_score(np.array([[1.0, 0.0, 0.0]]), obs)[0] == 0.0


def test_rps_known_value():
    obs = one_hot(pd.Series(["H"]))
    rps = ranked_probability_score(np.array([[0.5, 0.3, 0.2]]), obs)[0]
    assert math.isclose(rps, 0.145)          # ((0.5)^2 + (0.2)^2) / 2


def test_rps_prefers_near_misses_to_far_misses():
    p = np.array([[0.7, 0.2, 0.1]])
    near = ranked_probability_score(p, one_hot(pd.Series(["D"])))[0]
    far = ranked_probability_score(p, one_hot(pd.Series(["A"])))[0]
    assert near < far


def test_log_loss_of_uniform_is_log3():
    obs = one_hot(pd.Series(["A"]))
    assert math.isclose(log_loss(np.full((1, 3), 1 / 3), obs)[0], math.log(3))


def test_bootstrap_detects_a_clear_difference():
    a, b = np.full(500, 0.10), np.full(500, 0.20)
    mean, lo, hi = paired_bootstrap_diff(a, b, n_boot=200)
    assert mean < 0 and hi < 0


# ---------- simulation ----------
def test_actual_table_orders_by_points():
    m = pd.DataFrame({"home": ["A", "B"], "away": ["B", "A"],
                      "home_goals": [2, 0], "away_goals": [0, 1]})
    t = actual_table(m)
    assert t.loc[0, "team"] == "A" and t.loc[0, "actual_points"] == 6


def test_simulation_probabilities_are_consistent():
    model = DixonColes(xi=0.0).fit(_synthetic_league())
    teams = ["S", "M1", "M2", "W"]
    fixtures = pd.DataFrame([(h, a) for h in teams for a in teams if h != a], columns=["home", "away"])
    sim = simulate_season(model, fixtures, n_sims=2000)
    assert math.isclose(sim["p_title"].sum(), 1.0, rel_tol=1e-9)
    assert sim.loc[sim["team"] == "S", "p_title"].iloc[0] > sim.loc[sim["team"] == "W", "p_title"].iloc[0]


def test_context_features_use_prior_results_only():
    features = build_context_features(_toy_matches())
    assert features.loc[0, "form_home"] == 1.0
    assert features.loc[1, "form_home"] == 3.0


def test_gradient_boosted_stacker_returns_three_probabilities():
    matches = _synthetic_league().assign(season=2018, result=lambda x: np.where(
        x.home_goals > x.away_goals, "H", np.where(x.home_goals == x.away_goals, "D", "A")))
    features = build_context_features(matches)
    model = GradientBoostedStacker().fit(features, matches["result"])
    p = model.predict_proba(features.iloc[:3])
    assert p.shape == (3, 3)
    assert np.allclose(p.sum(axis=1), 1.0)
