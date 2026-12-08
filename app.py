
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

st.set_page_config(
    page_title="Markus Football Intelligence",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Markus Football Intelligence")
st.caption("MFI v1.1 | Independent statistical model | No bookmaker odds")

REQUIRED = {
    "date", "home_team", "away_team",
    "home_goals", "away_goals"
}


def prepare_data(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(sorted(missing))
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_team"] = df["home_team"].fillna("").astype(str).str.strip()
    df["away_team"] = df["away_team"].fillna("").astype(str).str.strip()
    df["home_goals"] = pd.to_numeric(df["home_goals"], errors="coerce")
    df["away_goals"] = pd.to_numeric(df["away_goals"], errors="coerce")

    df = df.dropna(
        subset=["date", "home_goals", "away_goals"]
    )

    df = df[
        (df["home_team"] != "") &
        (df["away_team"] != "") &
        (df["home_goals"] >= 0) &
        (df["away_goals"] >= 0)
    ]

    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid completed matches found.")

    return df


def calculate_elo(df):
    ratings = {}

    for row in df.itertuples(index=False):
        home = row.home_team
        away = row.away_team

        rh = ratings.get(home, 1500.0)
        ra = ratings.get(away, 1500.0)

        expected = 1 / (
            1 + 10 ** ((ra - (rh + 60)) / 400)
        )

        if row.home_goals > row.away_goals:
            actual = 1.0
        elif row.home_goals == row.away_goals:
            actual = 0.5
        else:
            actual = 0.0

        margin = abs(row.home_goals - row.away_goals)
        multiplier = math.log1p(margin) if margin else 1.0
        change = 20 * multiplier * (actual - expected)

        ratings[home] = rh + change
        ratings[away] = ra - change

    return ratings


def team_rates(df, team, venue):
    if venue == "home":
        rows = df[df.home_team == team]
        scored = rows.home_goals.sum()
        conceded = rows.away_goals.sum()
        league_scored = max(df.home_goals.mean(), 0.1)
        league_conceded = max(df.away_goals.mean(), 0.1)
    else:
        rows = df[df.away_team == team]
        scored = rows.away_goals.sum()
        conceded = rows.home_goals.sum()
        league_scored = max(df.away_goals.mean(), 0.1)
        league_conceded = max(df.home_goals.mean(), 0.1)

    n = len(rows)
    prior = 5.0

    attack = (
        (scored + prior * league_scored) /
        (n + prior) / league_scored
    )

    defence = (
        (conceded + prior * league_conceded) /
        (n + prior) / league_conceded
    )

    return attack, defence, n


def score_matrix(home_goals, away_goals):
    matrix = np.zeros((9, 9))

    rho = -0.08

    for h in range(9):
        for a in range(9):
            probability = (
                poisson.pmf(h, home_goals) *
                poisson.pmf(a, away_goals)
            )

            if h == 0 and a == 0:
                probability *= 1 - home_goals * away_goals * rho
            elif h == 0 and a == 1:
                probability *= 1 + home_goals * rho
            elif h == 1 and a == 0:
                probability *= 1 + away_goals * rho
            elif h == 1 and a == 1:
                probability *= 1 - rho

            matrix[h, a] = max(0, probability)

    total = matrix.sum()
    return matrix / total if total else matrix


def predict(df, home, away):
    if home == away:
        raise ValueError("Select two different teams.")

    teams = set(df.home_team) | set(df.away_team)

    if home not in teams or away not in teams:
        raise ValueError("Team not found in the available data.")

    home_attack, home_defence, home_n = team_rates(
        df, home, "home"
    )

    away_attack, away_defence, away_n = team_rates(
        df, away, "away"
    )

    elo = calculate_elo(df)

    elo_difference = (
        elo.get(home, 1500) + 60 -
        elo.get(away, 1500)
    )

    elo_factor = np.clip(
        math.exp(elo_difference / 400 * 0.12),
        0.82,
        1.22
    )

    league_home = max(df.home_goals.mean(), 0.2)
    league_away = max(df.away_goals.mean(), 0.2)

    expected_home = np.clip(
        league_home * home_attack *
        away_defence * elo_factor,
        0.15, 4.5
    )

    expected_away = np.clip(
        league_away * away_attack *
        home_defence / elo_factor,
        0.15, 4.5
    )

    matrix = score_matrix(expected_home, expected_away)

    home_win = np.tril(matrix, -1).sum()
    draw = np.trace(matrix)
    away_win = np.triu(matrix, 1).sum()

    over25 = sum(
        matrix[h, a]
        for h in range(9)
        for a in range(9)
        if h + a >= 3
    )

    btts = matrix[1:, 1:].sum()

    scores = [
        (h, a, matrix[h, a])
        for h in range(9)
        for a in range(9)
    ]

    scores.sort(key=lambda x: x[2], reverse=True)

    sample = min(home_n, away_n)

    support = (
        "Strong" if sample >= 15
        else "Moderate" if sample >= 7
        else "Limited"
    )

    return {
        "home": home_win,
        "draw": draw,
        "away": away_win,
        "expected_home": expected_home,
        "expected_away": expected_away,
        "over25": over25,
        "btts": btts,
        "scores": scores[:5],
        "home_n": home_n,
        "away_n": away_n,
        "support": support,
        "home_elo": elo.get(home, 1500),
        "away_elo": elo.get(away, 1500)
    }


st.sidebar.header("MFI match database")

uploaded = st.sidebar.file_uploader(
    "Upload another results CSV (optional)",
    type=["csv"]
)

try:
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        source = "Uploaded CSV"
    elif Path("matches.csv").exists():
        raw = pd.read_csv("matches.csv")
        source = "Repository matches.csv"
    else:
        st.warning("No match database found. Please upload a results CSV.")
        st.stop()

    data = prepare_data(raw)

except Exception as error:
    st.error(f"Data loading error: {error}")
    st.stop()


teams = sorted(set(data.home_team) | set(data.away_team))

st.success(
    f"Loaded {len(data)} completed matches | "
    f"{len(teams)} teams | Source: {source}"
)

st.caption(
    f"Data period: {data.date.min().date()} "
    f"to {data.date.max().date()}"
)

st.warning(
    "Predictions depend on the quality and coverage of the available "
    "match data. This database is not yet a complete all-competitions database."
)

col1, col2 = st.columns(2)

with col1:
    home_team = st.selectbox("Home team", teams)

with col2:
    away_options = [t for t in teams if t != home_team]
    away_team = st.selectbox("Away team", away_options)

if st.button("RUN MFI PREDICTION", type="primary",
             use_container_width=True):

    try:
        result = predict(data, home_team, away_team)

        st.header(f"{home_team} vs {away_team}")

        st.subheader("Match outcome probabilities")

        c1, c2, c3 = st.columns(3)

        c1.metric("Home win", f"{result['home'] * 100:.1f}%")
        c2.metric("Draw", f"{result['draw'] * 100:.1f}%")
        c3.metric("Away win", f"{result['away'] * 100:.1f}%")

        st.subheader("Expected goals")

        g1, g2 = st.columns(2)

        g1.metric("Home expected goals",
                  f"{result['expected_home']:.2f}")

        g2.metric("Away expected goals",
                  f"{result['expected_away']:.2f}")

        st.subheader("Other probabilities")

        m1, m2 = st.columns(2)

        m1.metric("Over 2.5 goals",
                  f"{result['over25'] * 100:.1f}%")

        m2.metric("Both teams to score",
                  f"{result['btts'] * 100:.1f}%")

        st.subheader("Top five exact-score estimates")

        score_table = pd.DataFrame([
            {
                "Score": f"{h}-{a}",
                "Probability": f"{p * 100:.2f}%"
            }
            for h, a, p in result["scores"]
        ])

        st.dataframe(
            score_table,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Model diagnostics")

        d1, d2, d3 = st.columns(3)

        d1.metric("Home sample", result["home_n"])
        d2.metric("Away sample", result["away_n"])
        d3.metric("Data support", result["support"])

        st.caption(
            f"Elo ratings: {home_team} {result['home_elo']:.0f} | "
            f"{away_team} {result['away_elo']:.0f}"
        )

        st.caption(
            "Data support measures sample size, not prediction accuracy. "
            "Exact-score probabilities are estimates, not guarantees."
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")


with st.expander("MFI methodology"):
    st.write(
        "MFI combines home and away attack strength, defensive strength, "
        "Elo ratings, Poisson goal probabilities and a Dixon-Coles "
        "low-score adjustment. Bookmaker odds are not model inputs."
    )

    st.write(
        "Future development includes competition-aware data, recent-form "
        "weighting, head-to-head context where available, squad information, "
        "and probability calibration."
    )
