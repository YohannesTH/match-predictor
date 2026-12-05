"""Download and clean English Premier League results (footballcsv/england on GitHub)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BASE_URL, FIRST_SEASON, LAST_SEASON, RAW_DIR, XG_MATCHES_PATH


def season_label(start_year: int) -> str:
    """2015 -> '2015-16'."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def season_url(start_year: int) -> str:
    decade = f"{start_year // 10 * 10}s"
    return f"{BASE_URL}/{decade}/{season_label(start_year)}/eng.1.csv"


def clean_team_name(name: str) -> str:
    """'Manchester United FC' -> 'Manchester United', 'AFC Bournemouth' -> 'Bournemouth'."""
    name = re.sub(r"^(AFC)\s+", "", name.strip())
    name = re.sub(r"\s+(FC|AFC)$", "", name)
    return name


def parse_raw(raw: pd.DataFrame, start_year: int) -> pd.DataFrame:
    """Convert a raw footballcsv table into a tidy results frame."""
    df = raw.rename(columns={"Date": "date", "Team 1": "home", "Team 2": "away", "FT": "ft"})
    df = df.dropna(subset=["ft"]).copy()
    goals = df["ft"].str.extract(r"(\d+)\s*-\s*(\d+)").astype(float)
    df["home_goals"], df["away_goals"] = goals[0], goals[1]
    df = df.dropna(subset=["home_goals", "away_goals"])
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)
    df["date"] = pd.to_datetime(df["date"], format="%a %b %d %Y")
    df["home"] = df["home"].map(clean_team_name)
    df["away"] = df["away"].map(clean_team_name)
    df["season"] = start_year
    df["result"] = np.select(
        [df["home_goals"] > df["away_goals"], df["home_goals"] == df["away_goals"]],
        ["H", "D"], default="A",
    )
    return df[["season", "date", "home", "away", "home_goals", "away_goals", "result"]]


def load_season(start_year: int, cache_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one season, downloading and caching the CSV on first use."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"eng1_{season_label(start_year)}.csv"
    if not path.exists():
        raw = pd.read_csv(season_url(start_year))
        tmp = path.with_suffix(".tmp")
        raw.to_csv(tmp, index=False)
        tmp.replace(path)
    return parse_raw(pd.read_csv(path), start_year)


def load_matches(first: int = FIRST_SEASON, last: int = LAST_SEASON) -> pd.DataFrame:
    """All matches, optionally enriched with precomputed match-level xG.

    The xG file is intentionally separate from the result download because xG
    is not part of the footballcsv schema. It must contain ``date``, ``home``,
    ``away``, ``home_xg`` and ``away_xg`` columns. A missing file is allowed so
    the historical results-only tests and data workflow remain usable.
    """
    frames = [load_season(y) for y in range(first, last + 1)]
    matches = pd.concat(frames, ignore_index=True)
    matches = matches.sort_values(["date", "home"]).reset_index(drop=True)
    if XG_MATCHES_PATH.exists():
        xg = pd.read_csv(XG_MATCHES_PATH)
        required = {"date", "home", "away", "home_xg", "away_xg"}
        missing = required - set(xg.columns)
        if missing:
            raise ValueError(f"xG file is missing required columns: {sorted(missing)}")
        xg["date"] = pd.to_datetime(xg["date"])
        xg["home"] = xg["home"].map(clean_team_name)
        xg["away"] = xg["away"].map(clean_team_name)
        xg = xg[["date", "home", "away", "home_xg", "away_xg"]]
        matches = matches.merge(xg, on=["date", "home", "away"], how="left", validate="one_to_one")
    return matches
