import io
import requests
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize

st.set_page_config(page_title="Global Football Betting Model", layout="wide")
st.title("Global Football Prediction & Value Model (Dixon-Coles)")
st.caption("Fetches live historical results across 18 major leagues worldwide to calculate fair odds, scorelines, and +EV edges.")

# --- 1. GLOBAL LEAGUE CATALOG ---
# Standard European season files (loads current 26/27 + previous 25/26 for deep sample size)
EURO_LEAGUES = {
    "England - Premier League": "E0",
    "England - Championship": "E1",
    "Spain - La Liga": "SP1",
    "Germany - Bundesliga": "D1",
    "Italy - Serie A": "I1",
    "France - Ligue 1": "F1",
    "Netherlands - Eredivisie": "N1",
    "Portugal - Primeira Liga": "P1",
    "Belgium - Pro League": "B1",
    "Turkey - Süper Lig": "T1",
    "Scotland - Premiership": "SC0",
    "Greece - Super League": "G1",
}

# Calendar-year / Extra leagues hosted in Football-Data's /new/ directory
EXTRA_LEAGUES = {
    "Brazil - Série A": "BRA",
    "USA - MLS": "USA",
    "Argentina - Primera División": "ARG",
    "Japan - J1 League": "JPN",
    "Mexico - Liga MX": "MEX",
    "Norway - Eliteserien": "NOR",
}

ALL_LEAGUES = {**EURO_LEAGUES, **EXTRA_LEAGUES}

@st.cache_data(ttl=3600)
def fetch_league_data(league_name):
    headers = {"User-Agent": "Mozilla/5.0"}
    frames = []

    if league_name in EURO_LEAGUES:
        code = EURO_LEAGUES[league_name]
        # Pull previous + current season so early/mid-season ratings are well-calibrated
        urls = [
            f"https://football-data.co.uk{code}.csv",
            f"https://football-data.co.uk{code}.csv",
        ]
        for url in urls:
            try:
                r = requests.get(url, headers=headers, timeout=10)
                if r.status_code == 200 and len(r.text) > 100:
                    df_part = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
                    if {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(df_part.columns):
                        frames.append(df_part[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]])
            except Exception:
                continue

    elif league_name in EXTRA_LEAGUES:
        code = EXTRA_LEAGUES[league_name]
        url = f"https://football-data.co.uk{code}.csv"
        try:
            r = requests.get(url, headers=headers, timeout=12)
            if r.status_code == 200 and len(r.text) > 100:
                df_part = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
                # Extra leagues use Home/Away/HG/AG column names
                rename_map = {"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG"}
                df_part = df_part.rename(columns=rename_map)
                if {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(df_part.columns):
                    # Keep last ~700 matches (~2 seasons) for fast, relevant fitting
                    frames.append(df_part[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].tail(700))
        except Exception:
            pass

    if not frames:
        return None

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df = df.dropna(subset=["FTHG", "FTAG"])
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    return df

def parse_uploaded_csv(uploaded_file):
    df = pd.read_csv(uploaded_file)
    rename_map = {"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG"}
    df = df.rename(columns=rename_map)
    required = {"HomeTeam", "AwayTeam", "FTHG", "FTAG"}
    if not required.issubset(df.columns):
        st.error(f"CSV must contain columns: {required}")
        return None
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date")
    else:
        df["Date"] = pd.date_range(end=pd.Timestamp.today(), periods=len(df))
    return df

# --- 2. DIXON-COLES MODEL ---
def tau(x, y, lambda_x, mu_y, rho):
    if x == 0 and y == 0:
        return 1 - (lambda_x * mu_y * rho)
    elif x == 0 and y == 1:
        return 1 + (lambda_x * rho)
    elif x == 1 and y == 0:
        return 1 + (mu_y * rho)
    elif x == 1 and y == 1:
        return 1 - rho
    return 1.0

@st.cache_resource
def fit_dixon_coles(df, xi=0.002):
    teams = sorted(list(set(df["HomeTeam"]).union(set(df["AwayTeam"]))))
    n_teams = len(teams)
    team_idx = {team: i for i, team in enumerate(teams)}

    home_idx = df["HomeTeam"].map(team_idx).values
    away_idx = df["AwayTeam"].map(team_idx).values
    home_goals = df["FTHG"].values
    away_goals = df["FTAG"].values

    max_date = df["Date"].max()
    days_diff = (max_date - df["Date"]).dt.days.values
    weights = np.exp(-xi * days_diff)

    init_params = np.concatenate([
        np.full(n_teams, 0.1),
        np.full(n_teams, -0.1),
        [0.25, -0.05]
    ])

    def neg_log_likelihood(params):
        att = params[:n_teams]
        defn = params[n_teams:2 * n_teams]
        home_adv = params[2 * n_teams]
        rho = params[2 * n_teams + 1]

        lam = np.exp(att[home_idx] + defn[away_idx] + home_adv)
        mu = np.exp(att[away_idx] + defn[home_idx])

        tau_vals = np.ones_like(lam)
        m00 = (home_goals == 0) & (away_goals == 0)
        m01 = (home_goals == 0) & (away_goals == 1)
        m10 = (home_goals == 1) & (away_goals == 0)
        m11 = (home_goals == 1) & (away_goals == 1)

        tau_vals[m00] = 1 - (lam[m00] * mu[m00] * rho)
        tau_vals[m01] = 1 + (lam[m01] * rho)
        tau_vals[m10] = 1 + (mu[m10] * rho)
        tau_vals[m11] = 1 - rho

        if np.any(tau_vals <= 1e-10):
            return 1e10

        log_lik = weights * (
            np.log(tau_vals)
            + poisson.logpmf(home_goals, lam)
            + poisson.logpmf(away_goals, mu)
        )
        reg = 0.01 * (np.sum(att ** 2) + np.sum(defn ** 2))
        return -np.sum(log_lik) + reg

    constraints = [{"type": "eq", "fun": lambda p: np.mean(p[:n_teams])}]
    bounds = [(-3, 3)] * (2 * n_teams) + [(-1, 1.5), (-0.5, 0.5)]

    res = minimize(
        neg_log_likelihood,
        init_params,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 600}
    )

    params = res.x
    ratings = pd.DataFrame({
        "Team": teams,
        "Attack": params[:n_teams],
        "Defense": params[n_teams:2 * n_teams]
    })
    return ratings, params[2 * n_teams], params[2 * n_teams + 1]

def predict_match(home_team, away_team, ratings, home_adv, rho, max_goals=8):
    r_home = ratings[ratings["Team"] == home_team].iloc[0]
    r_away = ratings[ratings["Team"] == away_team].iloc[0]

    lam = np.exp(r_home["Attack"] + r_away["Defense"] + home_adv)
    mu = np.exp(r_away["Attack"] + r_home["Defense"])

    matrix = np.zeros((max_goals + 1, max_goals + 1))
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            matrix[i, j] = tau(i, j, lam, mu, rho) * poisson.pmf(i, lam) * poisson.pmf(j, mu)
    matrix /= matrix.sum()

    home_win = np.sum(np.tril(matrix, -1))
    draw = np.sum(np.diag(matrix))
    away_win = np.sum(np.triu(matrix, 1))

    under_25 = sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if i + j <= 2)
    over_25 = 1.0 - under_25
    btts_yes = sum(matrix[i, j] for i in range(1, max_goals + 1) for j in range(1, max_goals + 1))

    return {
        "exp_home_goals": lam,
        "exp_away_goals": mu,
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
        "over_25": over_25,
        "under_25": under_25,
        "btts_yes": btts_yes,
        "matrix": matrix
    }

# --- 3. SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("1. League & Data Source")
    selected_league = st.selectbox("Select Major League", list(ALL_LEAGUES.keys()), index=0)
    uploaded = st.file_uploader("Or Upload Custom League CSV", type=["csv"])

    st.header("2. Model & Bankroll Settings")
    xi = st.slider("Time-Decay Weight (xi)", 0.000, 0.010, 0.002, step=0.0005, format="%.4f")
    bankroll = st.number_input("Bankroll ($)", min_value=10.0, value=1000.0, step=50.0)
    kelly_mult = st.selectbox("Kelly Fraction", [0.25, 0.5, 1.0], index=0, format_func=lambda x: f"{int(x*100)}% Kelly")

if uploaded:
    df = parse_uploaded_csv(uploaded)
    active_label = "Custom Uploaded CSV"
else:
    with st.spinner(f"Downloading latest match data for {selected_league}..."):
        df = fetch_league_data(selected_league)
    active_label = selected_league

if df is None or df.empty:
    st.error("Could not fetch data for this league right now. Try another league or upload a CSV.")
    st.stop()

# Filter teams to only those active in the most recent 6 months (avoids relegated teams cluttering dropdowns)
recent_cutoff = df["Date"].max() - pd.Timedelta(days=180)
recent_df = df[df["Date"] >= recent_cutoff]
active_teams = sorted(list(set(recent_df["HomeTeam"]).union(set(recent_df["AwayTeam"]))))

with st.spinner(f"Fitting Dixon-Coles ratings on {len(df)} matches..."):
    ratings, home_adv, rho = fit_dixon_coles(df, xi=xi)

st.info(
    f"**Active League:** {active_label} | **Matches Trained:** {len(df)} "
    f"({df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}) | "

