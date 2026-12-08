import math
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import poisson

st.set_page_config(page_title="Markus Football Intelligence", page_icon="⚽", layout="wide")

st.title("⚽ Markus Football Intelligence")
st.caption("MFI v1.0 • Independent statistical football analysis • No bookmaker odds")

REQUIRED = {"date", "home_team", "away_team", "home_goals", "away_goals"}

def prepare_data(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    df["home_goals"] = pd.to_numeric(df["home_goals"], errors="coerce")
    df["away_goals"] = pd.to_numeric(df["away_goals"], errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team", "home_goals", "away_goals"])
    df = df[(df["home_goals"] >= 0) & (df["away_goals"] >= 0)]
    df = df.sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid completed matches found.")
    return df

def calculate_elo(df, k_factor=20, home_advantage=60):
    ratings = {}
    for row in df.itertuples(index=False):
        h, a = row.home_team, row.away_team
        rh, ra = ratings.get(h, 1500.0), ratings.get(a, 1500.0)
        expected_h = 1.0 / (1.0 + 10 ** ((ra - (rh + home_advantage)) / 400.0))
        if row.home_goals > row.away_goals:
            actual_h = 1.0
        elif row.home_goals == row.away_goals:
            actual_h = 0.5
        else:
            actual_h = 0.0
        margin = abs(row.home_goals - row.away_goals)
        multiplier = math.log1p(margin) if margin else 1.0
        change = k_factor * multiplier * (actual_h - expected_h)
        ratings[h] = rh + change
        ratings[a] = ra - change
    return ratings

def team_rates(df, team, side, prior_matches=5.0):
    if side == "home":
        rows = df[df.home_team == team]
        scored = rows.home_goals.sum()
        conceded = rows.away_goals.sum()
        n = len(rows)
        league_scored = df.home_goals.mean()
        league_conceded = df.away_goals.mean()
    else:
        rows = df[df.away_team == team]
        scored = rows.away_goals.sum()
        conceded = rows.home_goals.sum()
        n = len(rows)
        league_scored = df.away_goals.mean()
        league_conceded = df.home_goals.mean()

    # Empirical smoothing prevents extreme rates from tiny samples.
    attack = (scored + prior_matches * league_scored) / (n + prior_matches) / max(league_scored, 0.05)
    defence = (conceded + prior_matches * league_conceded) / (n + prior_matches) / max(league_conceded, 0.05)
    return attack, defence, n

def dixon_coles_tau(x, y, lam, mu, rho):
    if x == 0 and y == 0:
        return 1 - (lam * mu * rho)
    if x == 0 and y == 1:
        return 1 + (lam * rho)
    if x == 1 and y == 0:
        return 1 + (mu * rho)
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0

def make_score_matrix(lam, mu, rho=-0.08, max_goals=8):
    matrix = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            base = poisson.pmf(h, lam) * poisson.pmf(a, mu)
            matrix[h, a] = max(0.0, base * dixon_coles_tau(h, a, lam, mu, rho))
    total = matrix.sum()
    return matrix / total if total > 0 else matrix

def predict(df, home, away):
    if home == away:
        raise ValueError("Choose two different teams.")
    teams = set(df.home_team) | set(df.away_team)
    if home not in teams or away not in teams:
        raise ValueError("One or both teams are not present in the uploaded match data.")

    league_home = max(df.home_goals.mean(), 0.2)
    league_away = max(df.away_goals.mean(), 0.2)

    h_attack, _, h_n = team_rates(df, home, "home")
    _, h_defence, _ = team_rates(df, home, "away")
    a_attack, _, a_n = team_rates(df, away, "away")
    _, a_defence, _ = team_rates(df, away, "home")

    elo = calculate_elo(df)
    elo_diff = (elo.get(home, 1500) + 60) - elo.get(away, 1500)
    elo_factor = float(np.clip(math.exp(elo_diff / 400 * 0.12), 0.82, 1.22))

    lam = float(np.clip(league_home * h_attack * a_defence * elo_factor, 0.15, 4.5))
    mu = float(np.clip(league_away * a_attack * h_defence / elo_factor, 0.15, 4.5))

    matrix = make_score_matrix(lam, mu)
    home_win = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, 1).sum())
    over25 = float(sum(matrix[h, a] for h in range(9) for a in range(9) if h + a >= 3))
    btts = float(matrix[1:, 1:].sum())

    scores = []
    for h in range(9):
        for a in range(9):
            scores.append((h, a, float(matrix[h, a])))
    scores.sort(key=lambda item: item[2], reverse=True)

    sample_n = min(h_n, a_n)
    # This is a data-support indicator, not a measured accuracy probability.
    data_support = "Strong" if sample_n >= 15 else "Moderate" if sample_n >= 7 else "Limited"
    return {
        "lambda_home": lam, "lambda_away": mu, "elo_home": elo.get(home, 1500),
        "elo_away": elo.get(away, 1500), "home_win": home_win, "draw": draw,
        "away_win": away_win, "over25": over25, "btts": btts,
        "scores": scores[:5], "home_sample": h_n, "away_sample": a_n,
        "data_support": data_support
    }

with st.sidebar:
    st.header("Match data")
    uploaded = st.file_uploader("Upload historical results CSV", type=["csv"])
    st.markdown("**Required CSV columns**")
    st.code("date,home_team,away_team,home_goals,away_goals", language="text")
    st.caption("Use completed matches only. Keep competitions separate where possible.")

if uploaded is None:
    st.info("Upload a historical results CSV to activate MFI. No real match predictions are generated until match data is supplied.")
    st.subheader("CSV format example")
    example = pd.DataFrame([
        ["2026-08-01", "Team A", "Team B", 2, 1],
        ["2026-08-02", "Team C", "Team A", 0, 0],
        ["2026-08-03", "Team B", "Team C", 1, 2],
    ], columns=["date", "home_team", "away_team", "home_goals", "away_goals"])
    st.dataframe(example, use_container_width=True, hide_index=True)
    st.stop()

try:
    raw = pd.read_csv(uploaded)
    data = prepare_data(raw)
except Exception as exc:
    st.error(f"Could not read match data: {exc}")
    st.stop()

teams = sorted(set(data.home_team) | set(data.away_team))
st.success(f"Loaded {len(data):,} completed matches across {len(teams)} teams.")
st.caption(f"Data dates: {data.date.min().date()} to {data.date.max().date()}")

c1, c2 = st.columns(2)
with c1:
    home_team = st.selectbox("Home team", teams, index=0)
with c2:
    away_options = [t for t in teams if t != home_team]
    away_team = st.selectbox("Away team", away_options, index=0)

if st.button("Calculate MFI prediction", type="primary", use_container_width=True):
    try:
        result = predict(data, home_team, away_team)
        st.subheader(f"{home_team} vs {away_team}")
        st.caption("Probabilities are model estimates from the uploaded historical dataset, not guarantees.")
        p1, px, p2 = st.columns(3)
        p1.metric("Home win", f"{result['home_win'] * 100:.1f}%")
        px.metric("Draw", f"{result['draw'] * 100:.1f}%")
        p2.metric("Away win", f"{result['away_win'] * 100:.1f}%")

        left, right = st.columns(2)
        left.metric("Expected home goals", f"{result['lambda_home']:.2f}")
        right.metric("Expected away goals", f"{result['lambda_away']:.2f}")

        st.subheader("Other markets")
        m1, m2 = st.columns(2)
        m1.metric("Over 2.5 goals", f"{result['over25'] * 100:.1f}%")
        m2.metric("Both teams to score – Yes", f"{result['btts'] * 100:.1f}%")

        st.subheader("Most probable exact scores")
        score_df = pd.DataFrame([
            {"Score": f"{h}-{a}", "Probability": f"{p * 100:.2f}%"}
            for h, a, p in result["scores"]
        ])
        st.dataframe(score_df, use_container_width=True, hide_index=True)

        st.subheader("Model diagnostics")
        d1, d2, d3 = st.columns(3)
        d1.metric(f"{home_team} home matches", result["home_sample"])
        d2.metric(f"{away_team} away matches", result["away_sample"])
        d3.metric("Data support", result["data_support"])
        st.caption(
            f"Elo ratings: {home_team} {result['elo_home']:.0f} | "
            f"{away_team} {result['elo_away']:.0f}. "
            "Data support reflects sample size only; it is not a validated accuracy score."
        )
    except Exception as exc:
        st.error(str(exc))

with st.expander("MFI methodology and limitations"):
    st.write(
        "Version 1 combines smoothed home/away scoring and conceding rates, an Elo strength adjustment, "
        "independent Poisson goal distributions, and a Dixon-Coles correction to low-score outcomes. "
        "The current version is a transparent baseline, not a reproduction of Forebet's private model."
    )
    st.write(
        "Before using predictions operationally, MFI needs larger, competition-aware historical data, "
        "out-of-sample testing, probability calibration, and careful handling of promoted teams, "
        "neutral venues, red cards, and changing squads. The displayed data-support label is not a "
        "claim about prediction accuracy."
    )
