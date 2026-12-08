
import streamlit as st
import pandas as pd
import sqlite3
import requests
import hashlib
from datetime import datetime, timezone

st.set_page_config(
    page_title="MFI Football Database",
    page_icon="⚽",
    layout="wide"
)

DB = "mfi_database.db"
REPO = "L1nu-X/open-matchday"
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

def get_competitions():
    url = (
        f"https://api.github.com/repos/{REPO}"
        "/git/trees/master?recursive=1"
    )

    response = requests.get(url, timeout=40)
    response.raise_for_status()

    folders = set()

    for item in response.json().get("tree", []):
        path = item["path"]
        if (
            path.startswith("data/")
            and path.endswith(f"/results_{SEASON}.csv")
        ):
            folders.add(path.split("/")[1])

    return sorted(folders)

def load_competition(folder):
    url = (
        "https://raw.githubusercontent.com/"
        f"{REPO}/master/data/{folder}/results_{SEASON}.csv"
    )

    response = requests.get(url, timeout=40)
    response.raise_for_status()

    from io import StringIO
    df = pd.read_csv(StringIO(response.text))

    required = [
        "date", "home", "away", "ft_home", "ft_away"
    ]

    if not all(col in df.columns for col in required):
        raise ValueError("Unexpected CSV format")

    df = df.dropna(subset=required)

    return df, url

def save_competition(folder, df, source):
    imported = datetime.now(timezone.utc).isoformat()
    count = 0

    with connect() as con:
        con.execute("""
            INSERT OR REPLACE INTO competitions
            (folder, name, season)
            VALUES (?, ?, ?)
        """, (folder, folder.replace("_", " "), SEASON))

        for _, row in df.iterrows():
            home = str(row["home"]).strip()
            away = str(row["away"]).strip()
            date = str(row["date"])[:10]

            if not home or not away:
                continue

            hg = int(row["ft_home"])
            ag = int(row["ft_away"])

            if hg < 0 or ag < 0:
                continue

            identity = f"{folder}|{date}|{home}|{away}"
            match_id = hashlib.sha256(
                identity.encode()
            ).hexdigest()

            con.execute("""
                INSERT OR IGNORE INTO teams
                VALUES (?, ?)
            """, (
                hashlib.sha256(home.lower().encode()).hexdigest(),
                home
            ))

            con.execute("""
                INSERT OR IGNORE INTO teams
                VALUES (?, ?)
            """, (
                hashlib.sha256(away.lower().encode()).hexdigest(),
                away
            ))

            def optional_number(column):
                value = row.get(column)
                return (
                    int(value)
                    if pd.notna(value)
                    else None
                )

            con.execute("""
                INSERT OR REPLACE INTO matches (
                    match_id, competition, season, match_date,
                    home_team, away_team, home_goals, away_goals,
                    half_home, half_away, home_shots, away_shots,
                    home_corners, away_corners, source, imported_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                match_id, folder, SEASON, date,
                home, away, hg, ag,
                optional_number("ht_home"),
                optional_number("ht_away"),
                optional_number("home_shots"),
                optional_number("away_shots"),
                optional_number("home_corners"),
                optional_number("away_corners"),
                source, imported
            ))

            count += 1

    return count

create_database()

st.title("⚽ Markus Football Intelligence")
st.subheader("Stage 2 — Automatic Football Database")

st.write("Independent football statistics database.")
st.caption("No bookmaker odds are used in MFI predictions.")

if st.button("DISCOVER COMPETITIONS"):
    try:
        leagues = get_competitions()
        st.session_state["leagues"] = leagues
        st.success(f"Found {len(leagues)} competition folders.")
    except Exception as e:
        st.error(f"Could not discover competitions: {e}")

leagues = st.session_state.get("leagues", [])

if leagues:
    selected = st.multiselect(
        "Choose competitions to import",
        leagues,
        default=leagues[:3]
    )

    if st.button("IMPORT FOOTBALL DATABASE"):
        total = 0
        progress = st.progress(0)

        for index, folder in enumerate(selected):
            try:
                df, source = load_competition(folder)
                total += save_competition(
                    folder, df, source
                )
            except Exception as e:
                st.warning(f"{folder}: {e}")

            progress.progress((index + 1) / len(selected))

        st.success(
            f"Database import completed. "
            f"{total} match records processed."
        )

st.divider()
st.header("MFI Database Status")

with connect() as con:
    matches = pd.read_sql_query(
        "SELECT * FROM matches", con
    )
    teams = pd.read_sql_query(
        "SELECT * FROM teams", con
    )
    competitions = pd.read_sql_query(
        "SELECT * FROM competitions", con
    )

c1, c2, c3 = st.columns(3)
c1.metric("Matches stored", len(matches))
c2.metric("Teams stored", len(teams))
c3.metric("Competitions stored", len(competitions))

if not competitions.empty:
    st.subheader("Imported competitions")
    st.dataframe(competitions, use_container_width=True)

if not matches.empty:
    st.subheader("Recent imported results")
    st.dataframe(
        matches.tail(20),
        use_container_width=True
    )

st.caption(
    "MFI database prototype. Source data coverage varies by competition. "
    "SQLite storage on Streamlit Cloud is not permanent across all "
    "restarts; production deployment will need persistent storage."
)
