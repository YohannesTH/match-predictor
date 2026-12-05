"""Small Streamlit interface for fixture predictions."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from predictor.data import load_matches  # noqa: E402
from predictor.dixon_coles import DixonColes  # noqa: E402


@st.cache_data
def historical_matches() -> pd.DataFrame:
    return load_matches()


@st.cache_resource
def fitted_model(matches: pd.DataFrame) -> DixonColes:
    return DixonColes().fit(matches, as_of=matches["date"].max())


def predict_fixture(model: DixonColes, home: str, away: str) -> dict[str, float | str]:
    probabilities = model.predict_proba(home, away)
    home_goals, away_goals = model.expected_goals(home, away)
    return {
        "Fixture": f"{home} vs {away}",
        "Home win": probabilities[0],
        "Draw": probabilities[1],
        "Away win": probabilities[2],
        "Expected home goals": home_goals,
        "Expected away goals": away_goals,
    }


st.set_page_config(page_title="Match Predictor", page_icon="⚽")
st.title("Premier League match predictor")
st.caption("Dixon-Coles probabilities fitted on the repository's historical results and xG data.")

try:
    matches = historical_matches()
    model = fitted_model(matches)
except Exception as exc:  # pragma: no cover - depends on local data/network availability
    st.error(f"Could not load the historical data: {exc}")
    st.stop()

teams = sorted(set(matches["home"]) | set(matches["away"]))
st.sidebar.header("Upcoming fixture")
home = st.sidebar.selectbox("Home team", teams, index=teams.index("Arsenal") if "Arsenal" in teams else 0)
away_options = [team for team in teams if team != home]
away = st.sidebar.selectbox("Away team", away_options, index=away_options.index("Chelsea") if "Chelsea" in away_options else 0)

st.subheader("Fixture forecast")
forecast = predict_fixture(model, home, away)
st.dataframe(pd.DataFrame([forecast]), hide_index=True, use_container_width=True)
st.bar_chart(pd.DataFrame({"Probability": [forecast["Home win"], forecast["Draw"], forecast["Away win"]]}, index=["Home win", "Draw", "Away win"]))

st.divider()
st.subheader("Batch upcoming fixtures")
st.write("Upload a CSV with `home` and `away` columns to forecast multiple fixtures.")
upload = st.file_uploader("Upcoming fixtures CSV", type="csv")
if upload is not None:
    fixtures = pd.read_csv(upload)
    required = {"home", "away"}
    if not required.issubset(fixtures.columns):
        st.error("The CSV must contain `home` and `away` columns.")
    else:
        rows = [predict_fixture(model, row.home, row.away) for row in fixtures.itertuples()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
