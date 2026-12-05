"""Probabilistic scoring for ordered three-way outcomes (home win, draw, away win)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import OUTCOMES


def one_hot(results: pd.Series) -> np.ndarray:
    """Rows of [is_H, is_D, is_A]."""
    return np.column_stack([(results == o).to_numpy(dtype=float) for o in OUTCOMES])


def ranked_probability_score(probs: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Per-match RPS = 1/(r-1) * sum_{k<r} (cumP_k - cumO_k)^2, with r = 3 ordered outcomes.

    Unlike log loss it rewards being 'close': predicting a home win when the match was
    drawn is penalised less than predicting a home win when the away team won.
    """
    cum_p, cum_o = np.cumsum(probs, axis=1)[:, :-1], np.cumsum(obs, axis=1)[:, :-1]
    return np.sum((cum_p - cum_o) ** 2, axis=1) / (probs.shape[1] - 1)


def log_loss(probs: np.ndarray, obs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return -np.sum(obs * np.log(np.clip(probs, eps, 1)), axis=1)


def brier(probs: np.ndarray, obs: np.ndarray) -> np.ndarray:
    return np.sum((probs - obs) ** 2, axis=1)


def summarize(probs: np.ndarray, results: pd.Series) -> dict:
    obs = one_hot(results)
    return {
        "rps": ranked_probability_score(probs, obs).mean(),
        "log_loss": log_loss(probs, obs).mean(),
        "brier": brier(probs, obs).mean(),
        "accuracy": float((probs.argmax(axis=1) == obs.argmax(axis=1)).mean()),
    }


def paired_bootstrap_diff(per_match_a: np.ndarray, per_match_b: np.ndarray,
                          n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean difference (a - b) with a 95% bootstrap interval, resampling matches.

    Negative means model A has the lower (better) score.
    """
    rng = np.random.default_rng(seed)
    diff = per_match_a - per_match_b
    boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n_boot)]
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
