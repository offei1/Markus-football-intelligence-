

import streamlit as st
import pandas as pd
import math
from io import BytesIO
from urllib.request import urlopen
from datetime import date

st.set_page_config(
    page_title="Markus Football Intelligence",
    page_icon="⚽",
    layout="centered"
)

st.title("⚽ MARKUS FOOTBALL INTELLIGENCE")
st.caption("MFI — Balanced Multi-League Prediction System")
st.divider()

LEAGUES = {
    "English Premier League": "E0",
    "Spanish La Liga": "SP1",
    "Italian Serie A": "I1",
    "German Bundesliga": "D1",
    "French Ligue 1": "F1"
}

def season_codes(number=4):
    today = date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return [
        f"{year % 100:02d}{(year + 1) % 100:02d}"
        for year in range(start, start - number, -1)
    ]

def clean_matches(df, competition):
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = ["date", "hometeam", "awayteam", "fthg", "ftag"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()

    result = pd.DataFrame({
        "date": pd.to_datetime(df["date"], dayfirst=True, errors="coerce"),
        "home_team": df["hometeam"].astype(str).str.strip(),
        "away_team": df["awayteam"].astype(str).str.strip(),
        "home_goals": pd.to_numeric(df["fthg"], errors="coerce"),
        "away_goals": pd.to_numeric(df["ftag"], errors="coerce"),
        "competition": competition
    })

    result = result.dropna(subset=[
        "date", "home_goals", "away_goals"
    ])

    result = result[
        (result["home_team"] != "") &
        (result["away_team"] != "") &
        (result["home_team"].str.lower() != "nan") &
        (result["away_team"].str.lower() != "nan")
    ]

    return result

@st.cache_data(ttl=21600, show_spinner=False)
def load_all_leagues():
    frames = []
    errors = []

    for competition, code in LEAGUES.items():
        for season in season_codes():
            url = (
                "https://www.football-data.co.uk/"
                f"mmz4281/{season}/{code}.csv"
            )

            try:
                with urlopen(url, timeout=15) as response:
                    content = response.read()

                raw = pd.read_csv(
                    BytesIO(content),
                    encoding="cp1252",
                    on_bad_lines="skip"
                )

                cleaned = clean_matches(raw, competition)

                if not cleaned.empty:
                    cleaned["season"] = season
                    frames.append(cleaned)

            except Exception:
                errors.append(f"{competition} {season}")

    if frames:
        return pd.concat(frames, ignore_index=True), errors

    return pd.DataFrame(), errors

def load_local_database():
    try:
        df = pd.read_csv("matches.csv")
        df.columns = [str(c).strip().lower() for c in df.columns]

        required = [
            "date", "home_team", "away_team",
            "home_goals", "away_goals"
        ]

        if not all(c in df.columns for c in required):
            return pd.DataFrame()

        df["date"] = pd.to_datetime(
            df["date"], errors="coerce", dayfirst=True
        )

        df["home_goals"] = pd.to_numeric(
            df["home_goals"], errors="coerce"
        )
        df["away_goals"] = pd.to_numeric(
            df["away_goals"], errors="coerce"
        )

        df = df.dropna(subset=required)

        if "competition" not in df.columns:
            df["competition"] = "Existing database (matches.csv)"

        return df

    except Exception:
        return pd.DataFrame()

def weighted_average(values, half_life=8):
    values = list(values)

    if not values:
        return None

    ages = range(len(values) - 1, -1, -1)
    weights = [0.5 ** (age / half_life) for age in ages]

    return sum(v * w for v, w in zip(values, weights)) / sum(weights)

def build_stats(d):
    avg_h = d.home_goals.mean()
    avg_a = d.away_goals.mean()
    league_avg = (avg_h + avg_a) / 2

    stats = {}

    for team in set(d.home_team) | set(d.away_team):
        home = d[d.home_team == team]
        away = d[d.away_team == team]

        def strength(rate, average, games):
            if rate is None or average <= 0:
                return 1.0

            reliability = games / (games + 5)
            return 1 + reliability * (rate / average - 1)

        ha = weighted_average(home.home_goals)
        hd = weighted_average(home.away_goals)
        aa = weighted_average(away.away_goals)
        ad = weighted_average(away.home_goals)

        recent = d[
            (d.home_team == team) | (d.away_team == team)
        ].sort_values("date").tail(5)

        scored = []
        conceded = []

        for _, match in recent.iterrows():
            if match.home_team == team:
                scored.append(match.home_goals)
                conceded.append(match.away_goals)
            else:
                scored.append(match.away_goals)
                conceded.append(match.home_goals)

        rs = weighted_average(scored)
        rc = weighted_average(conceded)

        attack_form = (
            1.0 if rs is None else
            max(0.75, min(1.25, 0.75 + 0.25 * rs / league_avg))
        )

        defence_form = (
            1.0 if rc is None else
            max(0.75, min(1.25, 0.75 + 0.25 * rc / league_avg))
        )

        stats[team] = {
            "HA": strength(ha, avg_h, len(home)),
            "HD": strength(hd, avg_a, len(home)),
            "AA": strength(aa, avg_a, len(away)),
            "AD": strength(ad, avg_h, len(away)),
            "AF": attack_form,
            "DF": defence_form
        }

    return stats, avg_h, avg_a

def poisson(lam, goals):
    return math.exp(-lam) * lam ** goals / math.factorial(goals)

def predict(d, home, away):
    stats, avg_h, avg_a = build_stats(d)

    h = stats[home]
    a = stats[away]

    xh = avg_h * h["HA"] * a["AD"] * h["AF"] * a["DF"]
    xa = avg_a * a["AA"] * h["HD"] * a["AF"] * h["DF"]

    xh = max(0.1, min(xh, 5))
    xa = max(0.1, min(xa, 5))

    probabilities = [0.0, 0.0, 0.0]

    for hg in range(11):
        for ag in range(11):
            value = poisson(xh, hg) * poisson(xa, ag)

            if hg > ag:
                probabilities[0] += value
            elif hg == ag:
                probabilities[1] += value
            else:
                probabilities[2] += value

    total = sum(probabilities)
    probabilities = [v / total for v in probabilities]

    # Existing MFI probability calibration
    probabilities = [
        max(v, 1e-12) ** (1 / 1.2)
        for v in probabilities
    ]

    total = sum(probabilities)
    probabilities = [v / total for v in probabilities]

    return probabilities, xh, xa

try:
    with st.spinner("Loading football databases..."):
        online_data, errors = load_all_leagues()

    if not online_data.empty:
        data = online_data
        st.success(
            f"Multi-league database loaded: "
            f"{len(data)} matches | "
            f"{data.competition.nunique()} competitions"
        )
        st.caption("Source: Football-Data.co.uk")

    else:
        data = load_local_database()

        if data.empty:
            st.error("No match database could be loaded.")
            st.stop()

        st.warning(
            "Online data could not be loaded. "
            "Using your existing matches.csv database."
        )

    competitions = sorted(data.competition.dropna().unique())

    competition = st.selectbox(
        "Select competition",
        competitions
    )

    league_data = data[
        data.competition == competition
    ].sort_values("date").copy()

    teams = sorted(
        set(league_data.home_team) |
        set(league_data.away_team)
    )

    st.info(
        f"{competition}: {len(league_data)} matches | "
        f"{len(teams)} teams"
    )

    if len(teams) < 2:
        st.warning("Not enough teams in this competition.")
        st.stop()

    home = st.selectbox("Select home team", teams)

    away_options = [team for team in teams if team != home]

    away = st.selectbox("Select away team", away_options)

    if st.button("ANALYSE MATCH", use_container_width=True):
        probabilities, xh, xa = predict(
            league_data, home, away
        )

        names = ["HOME WIN", "DRAW", "AWAY WIN"]
        prediction = names[probabilities.index(max(probabilities))]

        st.divider()
        st.subheader(f"{home} vs {away}")

        st.metric("Expected goals", f"{xh:.2f} - {xa:.2f}")

        c1, c2, c3 = st.columns(3)

        c1.metric("Home win", f"{probabilities[0] * 100:.1f}%")
        c2.metric("Draw", f"{probabilities[1] * 100:.1f}%")
        c3.metric("Away win", f"{probabilities[2] * 100:.1f}%")

        st.subheader("MFI model prediction")
        st.header(prediction)

        ordered = sorted(probabilities, reverse=True)
        gap = ordered[0] - ordered[1]

        if ordered[0] >= 0.55 and gap >= 0.15:
            st.success("Strong model lean")
        elif ordered[0] >= 0.43 and gap >= 0.08:
            st.info("Moderate model lean")
        else:
            st.warning("Uncertain / balanced match")

        st.caption(
            "Experimental model. Probabilities are estimates, "
            "not guarantees."
        )

    st.divider()
    st.caption("© Markus Football Intelligence | MFI")

except Exception as e:
    st.error(f"MFI database error: {e}")
