"""Bivariate Poisson football model with a shared goal component."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from .dixon_coles import DEFAULT_RIDGE, DEFAULT_XI, MAX_GOALS


class BivariatePoisson:
    """Attack/defence model where both teams share a latent Poisson component."""

    def __init__(self, xi: float = DEFAULT_XI, ridge: float = DEFAULT_RIDGE):
        self.xi = xi
        self.ridge = ridge

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp | None = None):
        self.teams_ = sorted(set(matches["home"]) | set(matches["away"]))
        n = len(self.teams_)
        index = {team: i for i, team in enumerate(self.teams_)}
        home = matches["home"].map(index).to_numpy()
        away = matches["away"].map(index).to_numpy()
        hg_col = "home_xg" if "home_xg" in matches else "home_goals"
        ag_col = "away_xg" if "away_xg" in matches else "away_goals"
        hg = matches[hg_col].to_numpy(dtype=float)
        ag = matches[ag_col].to_numpy(dtype=float)
        if as_of is None:
            as_of = matches["date"].max() if "date" in matches else pd.Timestamp.now()
        age = (as_of - matches["date"]).dt.days.to_numpy(dtype=float) if "date" in matches else np.zeros(len(matches))
        weights = np.exp(-self.xi * np.maximum(age, 0.0))

        def unpack(theta):
            attack = theta[:n]
            defence = theta[n:2 * n]
            return attack, defence, theta[-2], theta[-1]

        def objective(theta):
            attack, defence, gamma, log_common = unpack(theta)
            l1 = np.exp(gamma + attack[home] - defence[away])
            l2 = np.exp(attack[away] - defence[home])
            l3 = np.exp(log_common)
            ll = sum(self._log_pmf(int(x), int(y), a, b, c)
                     for x, y, a, b, c in zip(hg, ag, l1, l2, np.full(len(l1), l3)))
            penalty = self.ridge * (np.sum(attack[1:] ** 2) + np.sum(defence[1:] ** 2))
            return -float(np.dot(weights, np.array([
                self._log_pmf(int(x), int(y), a, b, l3)
                for x, y, a, b in zip(hg, ag, l1, l2)
            ]))) + penalty

        theta0 = np.zeros(2 * n + 2)
        theta0[-1] = math.log(0.05)
        bounds = [(-3, 3)] * (2 * n) + [(-1, 1), (-6, 0)]
        result = minimize(objective, theta0, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": 500})
        self.attack_ = dict(zip(self.teams_, result.x[:n]))
        self.defence_ = dict(zip(self.teams_, result.x[n:2 * n]))
        self.gamma_ = float(result.x[-2])
        self.common_ = float(np.exp(result.x[-1]))
        return self

    @staticmethod
    def _log_pmf(x: int, y: int, l1: float, l2: float, l3: float) -> float:
        terms = []
        for k in range(min(x, y) + 1):
            terms.append((x - k) * np.log(l1) - gammaln(x - k + 1)
                         + (y - k) * np.log(l2) - gammaln(y - k + 1)
                         + k * np.log(l3) - gammaln(k + 1))
        return float(-(l1 + l2 + l3) + logsumexp(terms))

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        attack_h = self.attack_.get(home, 0.0)
        defence_h = self.defence_.get(home, 0.0)
        attack_a = self.attack_.get(away, 0.0)
        defence_a = self.defence_.get(away, 0.0)
        l1 = math.exp(self.gamma_ + attack_h - defence_a)
        l2 = math.exp(attack_a - defence_h)
        return l1 + self.common_, l2 + self.common_

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        eh, ea = self.expected_goals(home, away)
        l3 = self.common_
        l1, l2 = max(eh - l3, 1e-12), max(ea - l3, 1e-12)
        matrix = np.array([[np.exp(self._log_pmf(i, j, l1, l2, l3))
                            for j in range(MAX_GOALS + 1)]
                           for i in range(MAX_GOALS + 1)])
        return matrix / matrix.sum()

    def predict_proba(self, home: str, away: str) -> np.ndarray:
        matrix = self.score_matrix(home, away)
        return np.array([np.tril(matrix, -1).sum(), np.trace(matrix), np.triu(matrix, 1).sum()])
