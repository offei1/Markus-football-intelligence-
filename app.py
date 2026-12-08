
import streamlit as st
import pandas as pd
import sqlite3
import requests
import hashlib
import math
from datetime import datetime, timezone
from io import StringIO

st.set_page_config(
    page_title="Markus Football Intelligence",
    page_icon="⚽",
    layout="wide"
)

DB = "mfi_database.db"
REPO = "oladeeayo/open-matchday"
SEASON = "2627"


# ---------------- DATABASE ----------------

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

        # Add Stage 3 fields without deleting existing records.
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
            "confidence": "TEXT"
        }

        for column, data_type in additions.items():
            if column not in existing:
                con.execute(
                    f"ALTER TABLE predictions ADD COLUMN "
                    f"{column} {data_type}"
                )


# ---------------- STAGE 2 IMPORTER ----------------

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

    df = pd.read_csv(StringIO(response.text))

    required = ["date", "home", "away", "ft_home", "ft_away"]

    if not all(col in df.columns for col in required):
        raise ValueError("Unexpected CSV format")

    return df.dropna(subset=required), url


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

            for team in [home, away]:
                con.execute("""
                    INSERT OR IGNORE INTO teams
                    VALUES (?, ?)
                """, (
                    hashlib.sha256(
                        team.lower().encode()
                    ).hexdigest(),
                    team
                ))

            def optional_number(column):
                value = row.get(column)
                return int(value) if pd.notna(value) else None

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


# ---------------- STAGE 3 MATHEMATICS ----------------

def poisson_probability(goals, expected):
    if expected <= 0:
        return 0.0

    return (
        math.exp(-expected)
        * (expected ** goals)
        / math.factorial(goals)
    )


def team_statistics(data, team, venue):
    if venue == "home":
        selected = data[data["home_team"] == team].copy()
        selected["scored"] = selected["home_goals"]
        selected["conceded"] = selected["away_goals"]

    elif venue == "away":
        selected = data[data["away_team"] == team].copy()
        selected["scored"] = selected["away_goals"]
        selected["conceded"] = selected["home_goals"]

    else:
        home = data[data["home_team"] == team].copy()
        home["scored"] = home["home_goals"]
        home["conceded"] = home["away_goals"]

        away = data[data["away_team"] == team].copy()
        away["scored"] = away["away_goals"]
        away["conceded"] = away["home_goals"]

        selected = pd.concat([home, away])

    selected = selected.sort_values(
        "match_date", ascending=False
    ).head(10)

    if selected.empty:
        return None

    return {
        "matches": len(selected),
        "scored": selected["scored"].mean(),
        "conceded": selected["conceded"].mean()
    }


def smoothed_rate(observed, baseline, matches, prior=3):
    return (
        observed * matches + baseline * prior
    ) / (matches + prior)


def calculate_mfi(data, home, away, all_matches=None):
    data = data.copy()

    for column in ["home_goals", "away_goals"]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data = data.dropna(
        subset=["home_goals", "away_goals"]
    )

    data["match_date"] = pd.to_datetime(
        data["match_date"], errors="coerce"
    )
    data = data.dropna(subset=["match_date"])

    if data.empty:
        raise ValueError("No usable match results found.")

    league_home = data["home_goals"].mean()
    league_away = data["away_goals"].mean()

    if league_home <= 0 or league_away <= 0:
        raise ValueError("Insufficient scoring data.")

    h_home = team_statistics(data, home, "home")
    h_all = team_statistics(data, home, "all")
    a_away = team_statistics(data, away, "away")
    a_all = team_statistics(data, away, "all")

    if any(x is None for x in [h_home, h_all, a_away, a_all]):
        raise ValueError("Not enough team match history.")

    # Blend venue performance with overall recent form.
    h_attack = (
        0.70 * h_home["scored"]
        + 0.30 * h_all["scored"]
    )
    h_defence = (
        0.70 * h_home["conceded"]
        + 0.30 * h_all["conceded"]
    )

    a_attack = (
        0.70 * a_away["scored"]
        + 0.30 * a_all["scored"]
    )
    a_defence = (
        0.70 * a_away["conceded"]
        + 0.30 * a_all["conceded"]
    )

    # Smooth small samples towards competition averages.
    home_attack = smoothed_rate(
        h_attack, league_home,
        min(h_home["matches"], h_all["matches"])
    )
    home_defence = smoothed_rate(
        h_defence, league_away,
        min(h_home["matches"], h_all["matches"])
    )
    away_attack = smoothed_rate(
        a_attack, league_away,
        min(a_away["matches"], a_all["matches"])
    )
    away_defence = smoothed_rate(
        a_defence, league_home,
        min(a_away["matches"], a_all["matches"])
    )

    home_xg = (
        league_home
        * (home_attack / league_home)
        * (away_defence / league_home)
    )

    away_xg = (
        league_away
        * (away_attack / league_away)
        * (home_defence / league_away)
    )

 
    # H2H adjustment across all imported competitions
    h2h = history[
        (
            (history["home_team"] == home)
            & (history["away_team"] == away)
        )
        |
        (
            (history["home_team"] == away)
            & (history["away_team"] == home)
        )
    ].copy()

    h2h = h2h.sort_values(
        "match_date", ascending=False
    ).head(5)

    if len(h2h) >= 2:
        home_h2h = []
        away_h2h = []

        for _, row in h2h.iterrows():
            if row["home_team"] == home:
                home_h2h.append(float(row["home_goals"]))
                away_h2h.append(float(row["away_goals"]))
            else:
                home_h2h.append(float(row["away_goals"]))
                away_h2h.append(float(row["home_goals"]))

        home_xg = (
            0.90 * home_xg
            + 0.10 * (sum(home_h2h) / len(home_h2h))
        )

        away_xg = (
            0.90 * away_xg
            + 0.10 * (sum(away_h2h) / len(away_h2h))
        )

        # Small adjustment only; historical meetings are not decisive.
        home_xg = 0.90 * home_xg + 0.10 * (
            sum(home_h2h) / len(home_h2h)
        )
        away_xg = 0.90 * away_xg + 0.10 * (
            sum(away_h2h) / len(away_h2h)
        )

    home_xg = max(0.15, min(home_xg, 4.5))
    away_xg = max(0.15, min(away_xg, 4.5))

    # Score probability grid.
    scores = []

    for hg in range(9):
        for ag in range(9):
            probability = (
                poisson_probability(hg, home_xg)
                * poisson_probability(ag, away_xg)
            )
            scores.append((hg, ag, probability))

    total = sum(x[2] for x in scores)

    if total <= 0:
        raise ValueError("Could not calculate score probabilities.")

    home_win = sum(p for h, a, p in scores if h > a) / total
    draw = sum(p for h, a, p in scores if h == a) / total
    away_win = sum(p for h, a, p in scores if h < a) / total

    top_scores = sorted(
        scores, key=lambda x: x[2], reverse=True
    )[:5]

    sample_size = min(
        h_home["matches"],
        a_away["matches"]
    )

    if sample_size >= 8 and len(data) >= 100:
        confidence = "Moderate data coverage"
    elif sample_size >= 4:
        confidence = "Limited data coverage"
    else:
        confidence = "Low data coverage"

    return {
        "home_xg": home_xg,
        "away_xg": away_xg,
        "home_probability": home_win,
        "draw_probability": draw,
        "away_probability": away_win,
        "top_scores": top_scores,
        "h2h_count": len(h2h),
        "home_sample": h_home["matches"],
        "away_sample": a_away["matches"],
        "confidence": confidence
    }


# ---------------- APPLICATION ----------------

create_database()

st.title("⚽ Markus Football Intelligence")
st.subheader("Stage 3 — Independent Prediction Engine")
st.write(
    "MFI calculates football probabilities using historical "
    "match statistics. Bookmaker odds are excluded."
)

# Stage 2 database import controls.
with st.expander("Stage 2 — Database management"):
    if st.button("DISCOVER COMPETITIONS"):
        try:
            st.session_state["leagues"] = get_competitions()
            st.success(
                f"Found {len(st.session_state['leagues'])} competitions."
            )
        except Exception as e:
            st.error(f"Discovery error: {e}")

    leagues = st.session_state.get("leagues", [])

    if leagues:
        selected_leagues = st.multiselect(
            "Choose competitions to import",
            leagues,
            default=[]
        )

        if st.button("IMPORT FOOTBALL DATABASE"):
            if not selected_leagues:
                st.warning("Choose at least one competition.")
            else:
                total = 0
                progress = st.progress(0)

                for index, folder in enumerate(selected_leagues):
                    try:
                        df, source = load_competition(folder)
                        total += save_competition(
                            folder, df, source
                        )
                    except Exception as e:
                        st.warning(f"{folder}: {e}")

                    progress.progress(
                        (index + 1) / len(selected_leagues)
                    )

                st.success(
                    f"Import completed: {total} records processed."
                )

# Load stored data.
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
    available_competitions = sorted(
        matches["competition"].dropna().unique().tolist()
    )

    competition = st.selectbox(
        "Select competition",
        available_competitions
    )

    competition_data = matches[
        matches["competition"] == competition
    ].copy()

    available_teams = sorted(set(
        competition_data["home_team"].dropna().tolist()
        + competition_data["away_team"].dropna().tolist()
    ))

    if len(available_teams) >= 2:
        
        home_choices = available_teams

        home_team = st.selectbox(
            "Home team",
            home_choices
        )

        away_choices = [
            team for team in available_teams
            if team != home_team
        ]

        away_team = st.selectbox(
            "Away team",
            away_choices
        )

            "Home team", available_teams, index=0

        if st.button("CALCULATE MFI PREDICTION"):
            try:
                result = calculate_mfi(
                    competition_data,
                    home_team,
                    away_team,
                    matches
                )

                st.session_state["mfi_result"] = result
                st.session_state["mfi_fixture"] = (
                    competition, home_team, away_team
                )

            except Exception as e:
                st.error(f"MFI calculation error: {e}")

    else:
        st.warning("Not enough teams in this competition.")

if "mfi_result" in st.session_state:
    result = st.session_state["mfi_result"]
    competition, home_team, away_team = (
        st.session_state["mfi_fixture"]
    )

    st.divider()
    st.subheader(f"{home_team} vs {away_team}")

    st.caption(f"Competition: {competition}")

    st.markdown("### 1X2 probabilities")

    c1, c2, c3 = st.columns(3)
    c1.metric(
        f"{home_team} win",
        f"{result['home_probability'] * 100:.1f}%"
    )
    c2.metric(
        "Draw",
        f"{result['draw_probability'] * 100:.1f}%"
    )
    c3.metric(
        f"{away_team} win",
        f"{result['away_probability'] * 100:.1f}%"
    )

    st.markdown("### Expected goals")

    c1, c2 = st.columns(2)
    c1.metric(home_team, f"{result['home_xg']:.2f}")
    c2.metric(away_team, f"{result['away_xg']:.2f}")

    st.markdown("### Five most likely scorelines")

    score_rows = []

    for hg, ag, probability in result["top_scores"]:
        score_rows.append({
            "Score": f"{hg} - {ag}",
            "Probability": f"{probability * 100:.2f}%"
        })

    st.dataframe(
        pd.DataFrame(score_rows),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Data assessment")

    st.write(
        f"Home team's recent home matches used: "
        f"{result['home_sample']}"
    )
    st.write(
        f"Away team's recent away matches used: "
        f"{result['away_sample']}"
    )
    st.write(
        f"Head-to-head matches available: "
        f"{result['h2h_count']}"
    )
    st.write(f"Data coverage: {result['confidence']}")

    st.caption(
        "Confidence describes data coverage, not a proven chance "
        "that the prediction will be correct. Injuries and live "
        "team news are not included in this prototype."
    )

    if st.button("SAVE MFI PREDICTION"):
        with connect() as con:
            con.execute("""
                INSERT INTO predictions (
                    match_id,
                    home_probability,
                    draw_probability,
                    away_probability,
                    predicted_score,
                    created_at,
                    home_team,
                    away_team,
                    competition,
                    home_xg,
                    away_xg,
                    confidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                None,
                result["home_probability"],
                result["draw_probability"],
                result["away_probability"],
                f"{result['top_scores'][0][0]}-"
                f"{result['top_scores'][0][1]}",
                datetime.now(timezone.utc).isoformat(),
                home_team,
                away_team,
                competition,
                result["home_xg"],
                result["away_xg"],
                result["confidence"]
            ))

        st.success("MFI prediction saved.")

st.divider()
st.caption(
    "Markus Football Intelligence — evolving independent model. "
    "Predictions are experimental and require ongoing evaluation."
)

