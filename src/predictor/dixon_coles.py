"""Dixon-Coles (1997) model: independent Poisson goals with a low-score correction.

    home goals ~ Poisson(lam),  lam = exp(gamma + attack_home - defence_away)
    away goals ~ Poisson(mu),   mu  = exp(attack_away - defence_home)

The correction tau(x, y; lam, mu, rho) fixes the independence model's mispricing of
0-0, 1-0, 0-1 and 1-1. Recent matches get more weight through phi(t) = exp(-xi * age).
Parameters are found by maximum likelihood (L-BFGS-B) with a small ridge penalty that
keeps estimates for teams with little data close to average.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

MAX_GOALS = 10
DEFAULT_XI = 0.0019       # per day -> half-life of about one year
DEFAULT_RIDGE = 0.5
PROMOTED_ATTACK = -0.15   # defaults for teams the model has never seen
PROMOTED_DEFENCE = -0.15


def tau(x, y, lam, mu, rho):
    """Dixon-Coles correction factor for low-scoring results (1 elsewhere)."""
    x, y = np.asarray(x), np.asarray(y)
    t = np.ones(np.broadcast(x, y, lam, mu).shape)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


class DixonColes:
    def __init__(self, xi: float = DEFAULT_XI, ridge: float = DEFAULT_RIDGE) -> None:
        self.xi, self.ridge = xi, ridge
        self.teams_: list[str] = []
        self.attack_: dict[str, float] = {}
        self.defence_: dict[str, float] = {}
        self.gamma_ = 0.3
        self.rho_ = 0.0

    # ---- fitting -------------------------------------------------------------
    def _neg_log_lik(self, theta, hi, ai, x, y, w, n):
        att, dfn = theta[:n], theta[n:2 * n]
        gamma, rho = theta[2 * n], theta[2 * n + 1]
        lam = np.exp(gamma + att[hi] - dfn[ai])
        mu = np.exp(att[ai] - dfn[hi])
        t = tau(x, y, lam, mu, rho)
        if np.any(t <= 0):
            return 1e10
        ll = np.log(t) - lam + x * np.log(lam) - gammaln(x + 1) - mu + y * np.log(mu) - gammaln(y + 1)
        penalty = self.ridge * (np.sum(att**2) + np.sum(dfn**2))
        return -np.sum(w * ll) + penalty

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "DixonColes":
        """Fit on xG when available, otherwise use goals for legacy data.

        Match frames produced by :func:`predictor.data.load_matches` use
        ``home_xg`` and ``away_xg`` when an xG file is present. Keeping the
        goals fallback makes the model and its mathematical unit tests usable
        with old result-only frames, but production backtests should provide xG.
        """
        as_of = as_of or matches["date"].max()
        self.teams_ = sorted(set(matches["home"]) | set(matches["away"]))
        idx = {t: i for i, t in enumerate(self.teams_)}
        n = len(self.teams_)
        hi = matches["home"].map(idx).to_numpy()
        ai = matches["away"].map(idx).to_numpy()
        value_columns = ("home_xg", "away_xg") if {"home_xg", "away_xg"}.issubset(matches.columns) else ("home_goals", "away_goals")
        x = matches[value_columns[0]].to_numpy(dtype=float)
        y = matches[value_columns[1]].to_numpy(dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("xG values must be finite for every training match")
        age = (as_of - matches["date"]).dt.days.clip(lower=0).to_numpy()
        w = np.exp(-self.xi * age)

        theta0 = np.concatenate([np.zeros(2 * n), [0.3, -0.05]])
        bounds = [(-3, 3)] * (2 * n) + [(-1, 1), (-0.3, 0.3)]
        res = minimize(self._neg_log_lik, theta0, args=(hi, ai, x, y, w, n),
                       method="L-BFGS-B", bounds=bounds)
        theta = res.x
        self.attack_ = {t: theta[i] for t, i in idx.items()}
        self.defence_ = {t: theta[n + i] for t, i in idx.items()}
        self.gamma_, self.rho_ = theta[2 * n], theta[2 * n + 1]
        return self

    # ---- prediction ----------------------------------------------------------
    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        a_h = self.attack_.get(home, PROMOTED_ATTACK)
        d_h = self.defence_.get(home, PROMOTED_DEFENCE)
        a_a = self.attack_.get(away, PROMOTED_ATTACK)
        d_a = self.defence_.get(away, PROMOTED_DEFENCE)
        return float(np.exp(self.gamma_ + a_h - d_a)), float(np.exp(a_a - d_h))

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        """P(home goals = i, away goals = j) for i, j in 0..MAX_GOALS."""
        lam, mu = self.expected_goals(home, away)
        goals = np.arange(MAX_GOALS + 1)
        ph, pa = poisson.pmf(goals, lam), poisson.pmf(goals, mu)
        mat = np.outer(ph, pa)
        mat = mat * tau(goals[:, None], goals[None, :], lam, mu, self.rho_)
        return mat / mat.sum()

    def predict_proba(self, home: str, away: str) -> np.ndarray:
        """[P(home win), P(draw), P(away win)]."""
        m = self.score_matrix(home, away)
        return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
