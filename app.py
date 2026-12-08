import streamlit as st
import pandas as pd
import sqlite3
import requests
import hashlib
from datetime import datetime, timezone
from io import StringIO

from mfi_engine import MFIModel, MFIError, prepare_matches

st.set_page_config(
    page_title="Markus Football Intelligence",
    page_icon="⚽",
    layout="wide",
)

DB = "mfi_database.db"
REPO = "oladeeayo/open-matchday"
BRANCH = "master"
SEASON = "2627"


def connect():
    return sqlite3.connect(DB)


def create_database():
    with connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS competitions (
            folder TEXT PRIMARY KEY,
            name TEXT,
            season TEXT
        );
        CREATE TABLE IF NOT EXISTS teams (
            team_id TEXT PRIMARY KEY,
            team_name TEXT UNIQUE
        );
        CREATE TABLE IF NOT EXISTS matches (
            match_id TEXT PRIMARY KEY,
            competition TEXT,
            season TEXT,
            match_date TEXT,
            home_team TEXT,
            away_team TEXT,
            home_goals INTEGER,
            away_goals INTEGER,
            half_home INTEGER,
            half_away INTEGER,
            home_shots INTEGER,
            away_shots INTEGER,
            home_corners INTEGER,
            away_corners INTEGER,
            source TEXT,
            imported_at TEXT
        );
        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id TEXT,
            home_probability REAL,
            draw_probability REAL,
            away_probability REAL,
            predicted_score TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS evaluations (
            evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id TEXT,
            predicted_outcome TEXT,
            actual_outcome TEXT,
            evaluated_at TEXT
        );
        """)
        existing = {
            row[1] for row in
            con.execute("PRAGMA table_info(predictions)").fetchall()
        }
        additions = {
            "home_team": "TEXT",
            "away_team": "TEXT",
            "competition": "TEXT",
            "home_xg": "REAL",
            "away_xg": "REAL",
            "confidence": "TEXT",
            "over_2_5_probability": "REAL",
            "btts_yes_probability": "REAL",
        }
        for column, data_type in additions.items():
            if column not in existing:
                con.execute(
                    f"ALTER TABLE predictions ADD COLUMN {column} {data_type}"
                )


def get_competitions():
    url = f"https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1"
    response = requests.get(url, timeout=40)
    response.raise_for_status()
    folders = set()
    for item in response.json().get("tree", []):
        path = item.get("path", "")
        if path.startswith("data/") and path.endswith(f"/results_{SEASON}.csv"):
            folders.add(path.split("/")[1])
    return sorted(folders)


def load_competition(folder):
    url = (
        "https://raw.githubusercontent.com/"
        f"{REPO}/{BRANCH}/data/{folder}/results_{SEASON}.csv"
    )
    response = requests.get(url, timeout=40)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))
    required = ["date", "home", "away", "ft_home", "ft_away"]
    if not all(column in df.columns for column in required):
        raise ValueError("Unexpected CSV format: required columns are missing.")
    return df.dropna(subset=required), url


def save_competition(folder, df, source):
    imported_at = datetime.now(timezone.utc).isoformat()
    count = 0
    with connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO competitions (folder, name, season) VALUES (?, ?, ?)",
            (folder, folder.replace("_", " "), SEASON),
        )
        for _, row in df.iterrows():
            home = str(row["home"]).strip()
            away = str(row["away"]).strip()
            date = str(row["date"])[:10]
            if not home or not away or home == away:
                continue
            try:
                home_goals = int(float(row["ft_home"]))
                away_goals = int(float(row["ft_away"]))
            except (ValueError, TypeError, OverflowError):
                continue
            if home_goals < 0 or away_goals < 0:
                continue
            identity = f"{folder}|{date}|{home}|{away}"
            match_id = hashlib.sha256(identity.encode()).hexdigest()
            for team in (home, away):
                team_id = hashlib.sha256(team.lower().encode()).hexdigest()
                con.execute(
                    "INSERT OR IGNORE INTO teams (team_id, team_name) VALUES (?, ?)",
                    (team_id, team),
                )

            def optional_number(column):
                value = row.get(column)
                if pd.isna(value):
                    return None
                try:
                    return int(float(value))
                except (ValueError, TypeError, OverflowError):
                    return None

            con.execute("""
                INSERT OR REPLACE INTO matches (
                    match_id, competition, season, match_date,
                    home_team, away_team, home_goals, away_goals,
                    half_home, half_away, home_shots, away_shots,
                    home_corners, away_corners, source, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                match_id, folder, SEASON, date, home, away,
                home_goals, away_goals,
                optional_number("ht_home"), optional_number("ht_away"),
                optional_number("home_shots"), optional_number("away_shots"),
                optional_number("home_corners"), optional_number("away_corners"),
                source, imported_at,
            ))
            count += 1
    return count


def load_database():
    with connect() as con:
        matches = pd.read_sql_query("SELECT * FROM matches", con)
        teams = pd.read_sql_query("SELECT * FROM teams", con)
        competitions = pd.read_sql_query("SELECT * FROM competitions", con)
    return matches, teams, competitions


def save_prediction(result, competition):
    with connect() as con:
        con.execute("""
            INSERT INTO predictions (
                match_id, home_probability, draw_probability, away_probability,
                predicted_score, created_at, home_team, away_team, competition,
                home_xg, away_xg, confidence,
                over_2_5_probability, btts_yes_probability
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            None,
            result["home_probability"],
            result["draw_probability"],
            result["away_probability"],
            result["top_scores"][0]["score"],
            datetime.now(timezone.utc).isoformat(),
            result["home_team"],
            result["away_team"],
            competition,
            result["home_xg"],
            result["away_xg"],
            result["data_coverage"],
            result["over_2_5_probability"],
            result["btts_yes_probability"],
        ))


# ---------------- APPLICATION ----------------
create_database()
st.title("⚽ Markus Football Intelligence")
st.subheader("Independent Football Prediction Engine")
st.write(
    "MFI estimates probabilities from historical match results using an "
    "opponent-adjusted, recency-weighted Poisson model. Bookmaker odds are excluded."
)

with st.expander("Stage 2 — Database management"):
    if st.button("DISCOVER COMPETITIONS"):
        try:
            st.session_state["leagues"] = get_competitions()
            st.success(f"Found {len(st.session_state['leagues'])} competitions.")
        except Exception as exc:
            st.error(f"Competition discovery failed: {exc}")

    leagues = st.session_state.get("leagues", [])
    if leagues:
        selected_leagues = st.multiselect(
            "Choose competitions to import", leagues, default=[]
        )
        if st.button("IMPORT FOOTBALL DATABASE"):
            if not selected_leagues:
                st.warning("Choose at least one competition.")
            else:
                total = 0
                progress = st.progress(0)
                for index, folder in enumerate(selected_leagues):
                    try:
                        csv_data, source = load_competition(folder)
                        total += save_competition(folder, csv_data, source)
                    except Exception as exc:
                        st.warning(f"{folder}: {exc}")
                    progress.progress((index + 1) / len(selected_leagues))
                st.success(f"Import finished. {total} match records processed.")

matches, teams, competitions = load_database()
st.header("MFI Database Status")
c1, c2, c3 = st.columns(3)
c1.metric("Matches stored", len(matches))
c2.metric("Teams stored", len(teams))
c3.metric("Competitions stored", len(competitions))

st.divider()
st.header("MFI Match Analysis")
if matches.empty:
    st.warning("Import football results before making predictions.")
else:
    available_competitions = sorted(matches["competition"].dropna().unique().tolist())
    competition = st.selectbox("Select competition", available_competitions)
    competition_data = matches[matches["competition"] == competition].copy()
    try:
        usable = prepare_matches(competition_data.rename(columns={
            "match_date": "match_date",
            "home_team": "home_team",
            "away_team": "away_team",
            "home_goals": "home_goals",
            "away_goals": "away_goals",
        }))
        available_teams = sorted(set(usable.home_team).union(usable.away_team))
    except MFIError as exc:
        available_teams = []
        st.warning(str(exc))

    if len(available_teams) >= 2:
        home_team = st.selectbox("Home team", available_teams, key="mfi_home")
        away_choices = [team for team in available_teams if team != home_team]
        away_team = st.selectbox("Away team", away_choices, key="mfi_away")

        if st.button("CALCULATE MFI PREDICTION", type="primary"):
            try:
                model = MFIModel().fit(competition_data)
                result = model.predict(home_team, away_team)
                st.session_state["mfi_result"] = result
                st.session_state["mfi_fixture"] = competition
                st.session_state["mfi_model_info"] = model.fit_info
            except (MFIError, ValueError) as exc:
                st.error(f"MFI could not calculate this fixture: {exc}")
            except Exception as exc:
                st.error(f"Unexpected prediction error: {exc}")
    else:
        st.warning("This competition does not yet have enough usable teams/results.")

if "mfi_result" in st.session_state:
    result = st.session_state["mfi_result"]
    saved_competition = st.session_state["mfi_fixture"]
    st.divider()
    st.subheader(f"{result['home_team']} vs {result['away_team']}")
    st.caption(f"Competition: {saved_competition}")

    st.markdown("### 1X2 probabilities")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{result['home_team']} win", f"{result['home_probability'] * 100:.1f}%")
    c2.metric("Draw", f"{result['draw_probability'] * 100:.1f}%")
    c3.metric(f"{result['away_team']} win", f"{result['away_probability'] * 100:.1f}%")

    st.markdown("### Expected goals")
    c1, c2 = st.columns(2)
    c1.metric(result["home_team"], f"{result['home_xg']:.2f}")
    c2.metric(result["away_team"], f"{result['away_xg']:.2f}")

    st.markdown("### Goal markets")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Over 2.5", f"{result['over_2_5_probability'] * 100:.1f}%")
    c2.metric("Under 2.5", f"{result['under_2_5_probability'] * 100:.1f}%")
    c3.metric("BTTS — Yes", f"{result['btts_yes_probability'] * 100:.1f}%")
    c4.metric("BTTS — No", f"{result['btts_no_probability'] * 100:.1f}%")

    st.markdown("### Five most likely exact scores")
    score_table = pd.DataFrame([
        {"Score": item["score"], "Probability": f"{item['probability'] * 100:.2f}%"}
        for item in result["top_scores"]
    ])
    st.dataframe(score_table, use_container_width=True, hide_index=True)

    info = result["fit_info"]
    st.markdown("### Model and data assessment")
    st.write(f"Training matches: {info.matches_used}")
    st.write(f"Teams in model: {info.teams}")
    st.write(f"Latest match in dataset: {info.latest_match}")
    st.write(f"Model fitting converged: {'Yes' if info.converged else 'Not fully'}")
    st.write(f"Data coverage: {result['data_coverage']}")
    st.write(f"Probability total: {result['probability_sum'] * 100:.4f}%")
    st.caption(
        "Coverage is a description of available data, not the probability "
        "that a prediction will be correct. This version does not yet include "
        "injuries, confirmed lineups, xG feeds or live team news."
    )

    if st.button("SAVE MFI PREDICTION"):
        try:
            save_prediction(result, saved_competition)
            st.success("Prediction saved to the existing MFI database.")
        except Exception as exc:
            st.error(f"Could not save prediction: {exc}")

st.divider()
st.caption(
    "Markus Football Intelligence — evolving independent model. "
    "Predictions are experimental until validated on unseen historical matches."
)
