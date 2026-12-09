import io
import math
import requests
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize

# Markus Football Intelligence — independent, results-only Dixon–Coles model.
# No bookmaker prices are downloaded, read, or used in probability calculations.

st.set_page_config(page_title="Markus Football Intelligence", layout="wide")
st.title("Markus Football Intelligence")
st.caption("Independent football probabilities • Dixon–Coles model • No bookmaker odds")

MAIN_LEAGUES = {
    "England — Premier League": "E0", "England — Championship": "E1",
    "England — League One": "E2", "England — League Two": "E3",
    "Spain — La Liga": "SP1", "Spain — Segunda División": "SP2",
    "Germany — Bundesliga": "D1", "Germany — 2. Bundesliga": "D2",
    "Italy — Serie A": "I1", "Italy — Serie B": "I2",
    "France — Ligue 1": "F1", "France — Ligue 2": "F2",
    "Netherlands — Eredivisie": "N1", "Portugal — Primeira Liga": "P1",
    "Belgium — Pro League": "B1", "Turkey — Süper Lig": "T1",
    "Scotland — Premiership": "SC0", "Greece — Super League": "G1",
}
EXTRA_LEAGUES = {
    "Brazil — Série A": "BRA", "USA — MLS": "USA",
    "Argentina — Primera División": "ARG", "Japan — J1 League": "JPN",
    "Mexico — Liga MX": "MEX", "Norway — Eliteserien": "NOR",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MFI/1.0)"}
REQUIRED = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common Football-Data and user CSV headings to one schema."""
    aliases = {
        "Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG",
        "home_team": "HomeTeam", "away_team": "AwayTeam",
        "home_goals": "FTHG", "away_goals": "FTAG", "date": "Date",
        "fthg": "FTHG", "ftag": "FTAG",
    }
    df = df.rename(columns={c: aliases.get(c, c) for c in df.columns}).copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    for c in ["FTHG", "FTAG"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=REQUIRED).copy()
    df = df[(df["FTHG"] >= 0) & (df["FTAG"] >= 0)]
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip()
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip()
    df = df[(df["HomeTeam"] != "") & (df["AwayTeam"] != "")]
    return df.sort_values("Date").drop_duplicates(
        subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    ).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_main_league(code: str, seasons: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    errors = []
    for season in seasons:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
        try:
            response = requests.get(url, headers=HEADERS, timeout=20)
            response.raise_for_status()
            if len(response.content) < 100:
                continue
            raw = pd.read_csv(io.BytesIO(response.content), encoding="cp1252", on_bad_lines="skip")
            if set(REQUIRED).issubset(raw.columns):
                frames.append(raw[REQUIRED])
        except Exception as exc:
            errors.append(f"{season}: {exc}")
    if not frames:
        raise RuntimeError("No usable season files found. " + "; ".join(errors[-2:]))
    return standardise_columns(pd.concat(frames, ignore_index=True))


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_extra_league(code: str) -> pd.DataFrame:
    url = f"https://www.football-data.co.uk/new/{code}.csv"
    response = requests.get(url, headers=HEADERS, timeout=25)
    response.raise_for_status()
    raw = pd.read_csv(io.BytesIO(response.content), encoding="cp1252", on_bad_lines="skip")
    # Extra-league files can use either the long or short schema.
    raw = raw.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG"})
    return standardise_columns(raw)


def tau(home_goals, away_goals, lam, mu, rho):
    if home_goals == 0 and away_goals == 0:
        return 1 - lam * mu * rho
    if home_goals == 0 and away_goals == 1:
        return 1 + lam * rho
    if home_goals == 1 and away_goals == 0:
        return 1 + mu * rho
    if home_goals == 1 and away_goals == 1:
        return 1 - rho
    return 1.0


@st.cache_data(show_spinner=False)
def fit_dixon_coles(df: pd.DataFrame, xi: float):
    if len(df) < 30:
        raise ValueError(f"Only {len(df)} matches available; at least 30 are required for a basic fit.")
    teams = sorted(set(df["HomeTeam"]).union(df["AwayTeam"]))
    if len(teams) < 4:
        raise ValueError("Not enough distinct teams in the selected data.")
    idx = {team: i for i, team in enumerate(teams)}
    hi = df["HomeTeam"].map(idx).to_numpy(dtype=int)
    ai = df["AwayTeam"].map(idx).to_numpy(dtype=int)
    hg = df["FTHG"].to_numpy(dtype=int)
    ag = df["FTAG"].to_numpy(dtype=int)
    age_days = (df["Date"].max() - df["Date"]).dt.days.to_numpy(dtype=float)
    weights = np.exp(-xi * age_days)
    n = len(teams)

    # Parameters: team attacks, team defensive concessions, home advantage, rho.
    initial = np.r_[np.zeros(n), np.zeros(n), 0.20, -0.05]
    bounds = [(-3.0, 3.0)] * (2 * n) + [(-0.5, 1.5), (-0.20, 0.20)]

    def objective(p):
        attack, defence = p[:n], p[n:2*n]
        home_adv, rho = p[-2], p[-1]
        lam = np.exp(np.clip(attack[hi] + defence[ai] + home_adv, -5, 3))
        mu = np.exp(np.clip(attack[ai] + defence[hi], -5, 3))
        correction = np.ones(len(df), dtype=float)
        m00, m01 = (hg == 0) & (ag == 0), (hg == 0) & (ag == 1)
        m10, m11 = (hg == 1) & (ag == 0), (hg == 1) & (ag == 1)
        correction[m00] = 1 - lam[m00] * mu[m00] * rho
        correction[m01] = 1 + lam[m01] * rho
        correction[m10] = 1 + mu[m10] * rho
        correction[m11] = 1 - rho
        if np.any(correction <= 1e-9) or not np.all(np.isfinite(correction)):
            return 1e12
        ll = (np.log(correction) + poisson.logpmf(hg, lam) + poisson.logpmf(ag, mu)) * weights
        penalty = 0.015 * (np.sum(attack**2) + np.sum(defence**2))
        return float(-np.sum(ll) + penalty)

    constraints = [
        {"type": "eq", "fun": lambda p: np.mean(p[:n])},
        {"type": "eq", "fun": lambda p: np.mean(p[n:2*n])},
    ]
    result = minimize(objective, initial, method="SLSQP", bounds=bounds,
                      constraints=constraints, options={"maxiter": 1000, "ftol": 1e-9})
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Model fitting did not converge: {result.message}")
    p = result.x
    ratings = pd.DataFrame({"Team": teams, "Attack": p[:n], "Defence": p[n:2*n]})
    return ratings, float(p[-2]), float(p[-1]), float(result.fun)


def predict_match(home, away, ratings, home_adv, rho, max_goals=12):
    lookup = ratings.set_index("Team")
    if home not in lookup.index or away not in lookup.index:
        raise ValueError("One or both selected teams are not present in the training data.")
    h, a = lookup.loc[home], lookup.loc[away]
    lam = float(np.exp(np.clip(h.Attack + a.Defence + home_adv, -5, 3)))
    mu = float(np.exp(np.clip(a.Attack + h.Defence, -5, 3)))
    goals = np.arange(max_goals + 1)
    hp, ap = poisson.pmf(goals, lam), poisson.pmf(goals, mu)
    matrix = np.outer(hp, ap)
    # Dixon–Coles low-score adjustment, applied to the four affected cells.
    matrix[0, 0] *= tau(0, 0, lam, mu, rho)
    matrix[0, 1] *= tau(0, 1, lam, mu, rho)
    matrix[1, 0] *= tau(1, 0, lam, mu, rho)
    matrix[1, 1] *= tau(1, 1, lam, mu, rho)
    matrix = np.clip(matrix, 0, None)
    total = matrix.sum()
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("Invalid score probability matrix.")
    matrix /= total
    home_win = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, 1).sum())
    under25 = float(sum(matrix[i, j] for i in range(max_goals + 1)
                        for j in range(max_goals + 1) if i + j <= 2))
    btts = float(matrix[1:, 1:].sum())
    score_rows = []
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            score_rows.append((i, j, matrix[i, j]))
    score_rows.sort(key=lambda x: x[2], reverse=True)
    return {
        "home_xg": lam, "away_xg": mu,
        "home_win": home_win, "draw": draw, "away_win": away_win,
        "under25": under25, "over25": 1 - under25,
        "btts_yes": btts, "btts_no": 1 - btts,
        "scores": score_rows[:5], "matrix": matrix,
    }


def pct(x):
    return f"{100*x:.1f}%"


with st.sidebar:
    st.header("Data and model")
    source = st.radio("Data source", ["Football-Data main leagues", "Football-Data extra leagues", "Upload results CSV"])
    xi = st.slider("Recency weighting (xi)", 0.0000, 0.0100, 0.0020, 0.0005, format="%.4f")
    st.caption("Higher xi makes older matches lose influence faster.")
    if source == "Football-Data main leagues":
        league_name = st.selectbox("Competition", list(MAIN_LEAGUES))
        season_options = ["2627", "2526", "2425", "2324", "2223"]
        seasons = st.multiselect("Seasons to include", season_options, default=["2627", "2526"])
    elif source == "Football-Data extra leagues":
        league_name = st.selectbox("Competition", list(EXTRA_LEAGUES))
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])

if source == "Football-Data main leagues" and not seasons:
    st.warning("Select at least one season in the sidebar.")
    st.stop()

try:
    with st.spinner("Loading and cleaning match results..."):
        if source == "Football-Data main leagues":
            df = fetch_main_league(MAIN_LEAGUES[league_name], tuple(seasons))
            data_label = f"{league_name} ({', '.join(seasons)})"
        elif source == "Football-Data extra leagues":
            df = fetch_extra_league(EXTRA_LEAGUES[league_name])
            data_label = league_name
        else:
            if uploaded is None:
                st.info("Upload a CSV containing Date, HomeTeam, AwayTeam, FTHG and FTAG.")
                st.stop()
            df = standardise_columns(pd.read_csv(uploaded))
            data_label = "Uploaded results CSV"
    if df.empty:
        st.error("No valid completed matches were found in this dataset.")
        st.stop()
    with st.spinner(f"Fitting model using {len(df):,} completed matches..."):
        ratings, home_adv, rho, fit_loss = fit_dixon_coles(df, xi)
except Exception as exc:
    st.error(f"Data/model error: {exc}")
    st.stop()

teams = sorted(ratings["Team"].tolist())
recent_date = df["Date"].max()
st.success(f"Data loaded: {data_label} • {len(df):,} matches • {df['Date'].min():%d %b %Y} to {recent_date:%d %b %Y} • {len(teams)} teams")

st.subheader("Match selection")
c1, c2 = st.columns(2)
with c1:
    home_team = st.selectbox("Home team", teams, index=0)
with c2:
    away_options = [t for t in teams if t != home_team]
    away_team = st.selectbox("Away team", away_options, index=0)

if st.button("Run MFI prediction", type="primary", use_container_width=True):
    try:
        pred = predict_match(home_team, away_team, ratings, home_adv, rho)
        st.divider()
        st.subheader(f"{home_team} vs {away_team}")
        st.caption("Model probabilities are independent estimates from historical results, not guarantees.")
        p1, p2, p3 = st.columns(3)
        p1.metric("Home win", pct(pred["home_win"]), f"Fair odds {1/pred['home_win']:.2f}" if pred["home_win"] > 0 else "—")
        p2.metric("Draw", pct(pred["draw"]), f"Fair odds {1/pred['draw']:.2f}" if pred["draw"] > 0 else "—")
        p3.metric("Away win", pct(pred["away_win"]), f"Fair odds {1/pred['away_win']:.2f}" if pred["away_win"] > 0 else "—")
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Home expected goals", f"{pred['home_xg']:.2f}")
        g2.metric("Away expected goals", f"{pred['away_xg']:.2f}")
        g3.metric("Over 2.5 goals", pct(pred["over25"]))
        g4.metric("Under 2.5 goals", pct(pred["under25"]))
        b1, b2 = st.columns(2)
        b1.metric("BTTS — Yes", pct(pred["btts_yes"]))
        b2.metric("BTTS — No", pct(pred["btts_no"]))
        st.markdown("**Five most likely correct scores**")
        score_df = pd.DataFrame([
            {"Score": f"{h}–{a}", "Probability": pct(prob)}
            for h, a, prob in pred["scores"]
        ])
        st.dataframe(score_df, hide_index=True, use_container_width=True)
        st.markdown("**Team strength ratings**")
        rating_view = ratings[ratings["Team"].isin([home_team, away_team])].copy()
        rating_view["Attack"] = rating_view["Attack"].round(3)
        rating_view["Defence"] = rating_view["Defence"].round(3)
        st.dataframe(rating_view, hide_index=True, use_container_width=True)
        st.caption(f"Model diagnostics: home advantage={home_adv:.3f}; Dixon–Coles rho={rho:.3f}; optimisation objective={fit_loss:.2f}. Fair odds are 1 ÷ probability and contain no bookmaker margin.")
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")

with st.expander("Data and model notes"):
    st.write("This version uses completed full-time scores only. Betting-odds columns in source CSVs are discarded before modelling.")
    st.write("The model is competition-specific. Do not use a rating trained in one league to compare teams from another league without a cross-league strength adjustment.")
    st.write("Predictions are not calibrated guarantees. Injuries, line-ups, schedule congestion, managerial changes and other unavailable information are not included in this results-only version.")
    st.write("Football-Data CSV season files follow the mmz4281/season/division.csv pattern; extra-league files use the new/code.csv pattern.")
