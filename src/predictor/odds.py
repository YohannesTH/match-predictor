"""Football-data.co.uk bookmaker odds ingestion and probability conversion."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .config import ODDS_DIR
from .data import clean_team_name


ODDS_TEAM_ALIASES = {
    "Man United": "Manchester United",
    "Man City": "Manchester City",
    "Newcastle": "Newcastle United",
    "Tottenham": "Tottenham Hotspur",
    "West Ham": "West Ham United",
    "Wolves": "Wolverhampton Wanderers",
    "Norwich": "Norwich City",
    "Leicester": "Leicester City",
    "QPR": "Queens Park Rangers",
    "Swansea": "Swansea City",
    "Stoke": "Stoke City",
    "Hull": "Hull City",
    "Cardiff": "Cardiff City",
    "Bolton": "Bolton Wanderers",
    "Blackburn": "Blackburn Rovers",
    "Birmingham": "Birmingham City",
    "Wigan": "Wigan Athletic",
    "West Brom": "West Bromwich Albion",
    "Brighton": "Brighton & Hove Albion",
    "Huddersfield": "Huddersfield Town",
}


def clean_odds_team_name(name: object) -> str:
    if pd.isna(name):
        return ""
    cleaned = clean_team_name(str(name))
    return ODDS_TEAM_ALIASES.get(cleaned, cleaned)


def season_odds_url(start_year: int) -> str:
    """URL for the English Premier League CSV for a season start year."""
    return f"https://www.football-data.co.uk/mmz4281/{str(start_year)[-2:]}{str(start_year + 1)[-2:]}/E0.csv"


def _market_columns(columns: list[str], closing: bool) -> dict[str, list[str]]:
    suffix = "C" if closing else ""
    result = {}
    for outcome in ("H", "D", "A"):
        result[outcome] = [c for c in columns if re.search(rf"{suffix}{outcome}$", c)]
    return result


def _average_odds(raw: pd.DataFrame, closing: bool) -> pd.DataFrame:
    columns = _market_columns(list(raw.columns), closing)
    if not all(columns.values()):
        return pd.DataFrame(index=raw.index)
    return pd.DataFrame({o: raw[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
                         for o, cols in columns.items()})


def implied_probabilities(odds: np.ndarray | list[float], method: str = "normalized") -> np.ndarray:
    """Convert decimal H/D/A odds to probabilities.

    ``normalized`` removes the overround proportionally. ``shin`` solves the
    Shin insider-trading model for its market parameter and returns the implied
    probabilities under that model.
    """
    odds = np.asarray(odds, dtype=float)
    if odds.shape[-1] != 3 or np.any(~np.isfinite(odds)) or np.any(odds <= 1):
        raise ValueError("odds must contain three finite decimal prices greater than 1")
    q = 1.0 / odds
    if method == "normalized":
        return q / q.sum(axis=-1, keepdims=True)
    if method != "shin":
        raise ValueError("method must be 'normalized' or 'shin'")
    if q.ndim != 1:
        return np.vstack([implied_probabilities(row, method) for row in q])
    overround = q.sum()

    def total(z: float) -> float:
        root = np.sqrt(z * z + 4 * (1 - z) * q * q / overround)
        return np.sum((root - z) / (2 * (1 - z))) - 1

    z = 0.0 if np.isclose(overround, 1.0) else brentq(total, 0.0, 1.0 - 1e-12)
    root = np.sqrt(z * z + 4 * (1 - z) * q * q / overround)
    return (root - z) / (2 * (1 - z))


def parse_odds(raw: pd.DataFrame, season: int) -> pd.DataFrame:
    """Parse one football-data CSV, preferring closing odds when available."""
    raw = raw.copy()
    date_col = "Date"
    raw = raw.dropna(subset=[date_col, "HomeTeam", "AwayTeam"]).copy()
    raw[date_col] = pd.to_datetime(raw[date_col], format="mixed", dayfirst=True, errors="coerce")
    odds = _average_odds(raw, closing=True)
    odds_source = "closing"
    if odds.empty:
        odds = _average_odds(raw, closing=False)
        odds_source = "opening_or_preclosing"
    out = pd.DataFrame({
        "season": season,
        "date": raw[date_col],
        "home": raw["HomeTeam"].astype(str).map(clean_odds_team_name),
        "away": raw["AwayTeam"].astype(str).map(clean_odds_team_name),
        "odds_h": odds["H"], "odds_d": odds["D"], "odds_a": odds["A"],
        "odds_source": odds_source,
    })
    out = out.replace({"": np.nan}).dropna(subset=["date", "home", "away", "odds_h", "odds_d", "odds_a"])
    for method in ("normalized", "shin"):
        probs = np.vstack([implied_probabilities(row, method)
                           for row in out[["odds_h", "odds_d", "odds_a"]].to_numpy()])
        label = "market_normalized" if method == "normalized" else "market_shin"
        out[[f"{label}|H", f"{label}|D", f"{label}|A"]] = probs
    out["overround"] = 1 / out["odds_h"] + 1 / out["odds_d"] + 1 / out["odds_a"] - 1
    return out


def download_odds(first: int, last: int, output: Path = ODDS_DIR / "football_data.csv") -> pd.DataFrame:
    """Download and cache Premier League odds; intended to run on a laptop."""
    frames = []
    for season in range(first, last + 1):
        raw = pd.read_csv(season_odds_url(season))
        frames.append(parse_odds(raw, season))
    output.parent.mkdir(parents=True, exist_ok=True)
    odds = pd.concat(frames, ignore_index=True).sort_values("date")
    odds.to_csv(output, index=False)
    return odds


def blend(model: np.ndarray, market: np.ndarray, market_weight: float) -> np.ndarray:
    """Convex blend where weight 1.0 is market-only and 0.0 is model-only."""
    if not 0 <= market_weight <= 1:
        raise ValueError("market_weight must be between 0 and 1")
    return (1 - market_weight) * model + market_weight * market
