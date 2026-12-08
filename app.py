
import streamlit as st
import pandas as pd
import math
from io import BytesIO
from urllib.request import urlopen
from datetime import date

# ==================================================
# 1. APP CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Markus Football Intelligence",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ MARKUS FOOTBALL INTELLIGENCE")
st.caption("MFI | Balanced Multi-Competition Football Prediction Model")
st.divider()

# ==================================================
# 2. COMPETITIONS AND DATA SOURCES
# ==================================================

DOMESTIC_LEAGUES = {
    "English Premier League": "E0",
    "Spanish La Liga": "SP1",
    "Italian Serie A": "I1",
    "German Bundesliga": "D1",
    "French Ligue 1": "F1"
}

EUROPEAN_COMPETITIONS = {
    "UEFA Champions League": "UEFA_1_champions-league",
    "UEFA Europa League": "UEFA_1_europa-league",
    "UEFA Conference League": "UEFA_1_conference-league"
}

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "oladeeayo/open-matchday/master/data"
)

REQUEST_TIMEOUT = 15


def season_codes(number=4):
    today = date.today()
    start = today.year if today.month >= 7 else today.year - 1

    return [
        f"{year % 100:02d}{(year + 1) % 100:02d}"
        for year in range(start, start - number, -1)
    ]


def current_season():
    today = date.today()
    start = today.year if today.month >= 7 else today.year - 1

    return f"{start % 100:02d}{(start + 1) % 100:02d}"


# ==================================================
# 3. DATA CLEANING
# ==================================================

def clean_domestic(df, competition):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = [
        "date", "hometeam", "awayteam", "fthg", "ftag"
    ]

    if not all(c in df.columns for c in required):
        return pd.DataFrame()

    result = pd.DataFrame({
        "date": pd.to_datetime(
            df["date"], dayfirst=True, errors="coerce"
        ),
        "home_team": df["hometeam"].astype(str).str.strip(),
        "away_team": df["awayteam"].astype(str).str.strip(),
        "home_goals": pd.to_numeric(
            df["fthg"], errors="coerce"
        ),
        "away_goals": pd.to_numeric(
            df["ftag"], errors="coerce"
        ),
        "competition": competition
    })

    result = result.dropna(
        subset=[
            "date", "home_goals", "away_goals",
            "home_team", "away_team"
        ]
    )

    result = result[
        (result["home_team"] != "") &
        (result["away_team"] != "") &
        (result["home_team"].str.lower() != "nan") &
        (result["away_team"].str.lower() != "nan") &
        (result["home_goals"] >= 0) &
        (result["away_goals"] >= 0)
    ]

    return result


def clean_uefa(df, competition):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = [
        "date", "home", "away", "ft_home", "ft_away"
    ]

    if not all(c in df.columns for c in required):
        return pd.DataFrame()

    result = pd.DataFrame({
        "date": pd.to_datetime(
            df["date"], errors="coerce", dayfirst=False
        ),
        "home_team": df["home"].astype(str).str.strip(),
        "away_team": df["away"].astype(str).str.strip(),
        "home_goals": pd.to_numeric(
            df["ft_home"], errors="coerce"
        ),
        "away_goals": pd.to_numeric(
            df["ft_away"], errors="coerce"
        ),
        "competition": competition
    })

    result = result.dropna(
        subset=[
            "date", "home_goals", "away_goals",
            "home_team", "away_team"
        ]
    )

    result = result[
        (result["home_team"] != "") &
        (result["away_team"] != "") &
        (result["home_team"].str.lower() != "nan") &
        (result["away_team"].str.lower() != "nan") &
        (result["home_goals"] >= 0) &
        (result["away_goals"] >= 0)
    ]

    return result


def validate_database(df):
    if df.empty:
        return pd.DataFrame()

    required = [
        "date", "home_team", "away_team",
        "home_goals", "away_goals", "competition"
    ]

    if not all(column in df.columns for column in required):
        return pd.DataFrame()

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df["home_goals"] = pd.to_numeric(
        df["home_goals"], errors="coerce"
    )

    df["away_goals"] = pd.to_numeric(
        df["away_goals"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "date", "home_goals", "away_goals",
            "home_team", "away_team", "competition"
        ]
    )

    df = df[
        (df["home_goals"] >= 0) &
        (df["away_goals"] >= 0) &
        (df["home_team"].astype(str).str.strip() != "") &
        (df["away_team"].astype(str).str.strip() != "")
    ]

    df = df.drop_duplicates(
        subset=[
            "date", "home_team", "away_team",
            "home_goals", "away_goals", "competition"
        ]
    )

    return df.sort_values("date").reset_index(drop=True)


# ==================================================
# 4. DOMESTIC DATABASE
# ==================================================

@st.cache_data(ttl=21600, show_spinner=False)
def load_domestic():
    frames = []
    errors = []

    for competition, code in DOMESTIC_LEAGUES.items():
        for season in season_codes(4):
            url = (
                "https://www.football-data.co.uk/"
                f"mmz4281/{season}/{code}.csv"
            )

            try:
                with urlopen(url, timeout=REQUEST_TIMEOUT) as response:
                    content = response.read()

                raw = pd.read_csv(
                    BytesIO(content),
                    encoding="cp1252",
                    on_bad_lines="skip"
                )

                cleaned = clean_domestic(raw, competition)

                if not cleaned.empty:
                    cleaned["season"] = season
                    frames.append(cleaned)

            except Exception:
                errors.append(f"{competition} ({season})")

    if frames:
        return validate_database(
            pd.concat(frames, ignore_index=True)
        ), errors

    return pd.DataFrame(), errors


# ==================================================
# 5. EUROPEAN DATABASE
# ==================================================

@st.cache_data(ttl=21600, show_spinner=False)
def load_european():
    frames = []
    errors = []
    season = current_season()

    for competition, folder in EUROPEAN_COMPETITIONS.items():
        url = (
            f"{BASE_URL}/{folder}/"
            f"results_{season}.csv"
        )

        try:
            with urlopen(url, timeout=REQUEST_TIMEOUT) as response:
                content = response.read()

            raw = pd.read_csv(
                BytesIO(content),
                encoding="utf-8",
                on_bad_lines="skip"
            )

            cleaned = clean_uefa(raw, competition)

            if not cleaned.empty:
                cleaned["season"] = season
                frames.append(cleaned)
            else:
                errors.append(competition)

        except Exception:
            errors.append(competition)

    if frames:
        return validate_database(
            pd.concat(frames, ignore_index=True)
        ), errors

    return pd.DataFrame(), errors


# ==================================================
# 6. OPTIONAL LOCAL DATABASE
# ==================================================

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

        if "competition" not in df.columns:
            df["competition"] = "Local database"

        return validate_database(df)

    except Exception:
        return pd.DataFrame()


# ==================================================
# 7. MATHEMATICAL MODEL
# ==================================================

def weighted_average(values, half_life=8):
    values = list(values)

    if not values:
        return None

    weights = [
        0.5 ** (age / half_life)
        for age in range(len(values) - 1, -1, -1)
    ]

    denominator = sum(weights)

    if denominator <= 0:
        return None

    return sum(
        value * weight
        for value, weight in zip(values, weights)
    ) / denominator


def safe_strength(rate, average, games):
    if rate is None or average is None or average <= 0:
        return 1.0

    reliability = games / (games + 5)

    strength = 1 + reliability * (rate / average - 1)

    return max(0.50, min(1.80, strength))


def build_stats(data):
    data = validate_database(data)

    if data.empty:
        raise ValueError("The selected competition has no valid match data.")

    avg_h = float(data["home_goals"].mean())
    avg_a = float(data["away_goals"].mean())

    if avg_h <= 0 or avg_a <= 0:
        raise ValueError("The competition goal averages are invalid.")

    league_avg = (avg_h + avg_a) / 2

    stats = {}

    teams = (
        set(data["home_team"].unique()) |
        set(data["away_team"].unique())
    )

    for team in teams:
        home = data[data["home_team"] == team]
        away = data[data["away_team"] == team]

        ha = weighted_average(home["home_goals"])
        hd = weighted_average(home["away_goals"])

        aa = weighted_average(away["away_goals"])
        ad = weighted_average(away["home_goals"])

        recent = data[
            (data["home_team"] == team) |
            (data["away_team"] == team)
        ].sort_values("date").tail(5)

        scored = []
        conceded = []
        results = []

        for _, match in recent.iterrows():
            if match["home_team"] == team:
                gf = float(match["home_goals"])
                ga = float(match["away_goals"])
            else:
                gf = float(match["away_goals"])
                ga = float(match["home_goals"])

            scored.append(gf)
            conceded.append(ga)

            if gf > ga:
                results.append("W")
            elif gf == ga:
                results.append("D")
            else:
                results.append("L")

        recent_scored = weighted_average(scored)
        recent_conceded = weighted_average(conceded)

        if recent_scored is None:
            attack_form = 1.0
        else:
            attack_form = max(
                0.80,
                min(1.20, recent_scored / league_avg)
            )

        if recent_conceded is None:
            defence_form = 1.0
        else:
            defence_form = max(
                0.80,
                min(1.20, recent_conceded / league_avg)
            )

        stats[team] = {
            "HA": safe_strength(ha, avg_h, len(home)),
            "HD": safe_strength(hd, avg_a, len(home)),
            "AA": safe_strength(aa, avg_a, len(away)),
            "AD": safe_strength(ad, avg_h, len(away)),
            "AF": attack_form,
            "DF": defence_form,
            "form": results,
            "scored": recent_scored,
            "conceded": recent_conceded,
            "total_matches": len(home) + len(away),
            "home_matches": len(home),
            "away_matches": len(away)
        }

    return stats, avg_h, avg_a


def poisson(lam, goals):
    if lam < 0:
        return 0.0

    return (
        math.exp(-lam) *
        lam ** goals /
        math.factorial(goals)
    )


def poisson_distribution(lam, maximum=10):
    values = [
        poisson(lam, goals)
        for goals in range(maximum + 1)
    ]

    total = sum(values)

    if total <= 0:
        raise ValueError("Unable to calculate goal probabilities.")

    return [value / total for value in values]


def predict(data, home, away):
    stats, avg_h, avg_a = build_stats(data)

    if home not in stats or away not in stats:
        raise ValueError("One or both teams are missing from the database.")

    h = stats[home]
    a = stats[away]

    # Expected goals
    xh = (
        avg_h *
        h["HA"] *
        a["AD"] *
        h["AF"] *
        a["DF"]
    )

    xa = (
        avg_a *
        a["AA"] *
        h["HD"] *
        a["AF"] *
        h["DF"]
    )

    xh = max(0.10, min(xh, 5.0))
    xa = max(0.10, min(xa, 5.0))

    home_dist = poisson_distribution(xh, 10)
    away_dist = poisson_distribution(xa, 10)

    score_matrix = []

    for hg in range(11):
        for ag in range(11):
            probability = home_dist[hg] * away_dist[ag]
            score_matrix.append((hg, ag, probability))

    raw_home = sum(
        p for hg, ag, p in score_matrix if hg > ag
    )

    raw_draw = sum(
        p for hg, ag, p in score_matrix if hg == ag
    )

    raw_away = sum(
        p for hg, ag, p in score_matrix if hg < ag
    )

    probabilities = [raw_home, raw_draw, raw_away]
    total = sum(probabilities)

    if total <= 0:
        raise ValueError("Unable to calculate match probabilities.")

    probabilities = [
        value / total for value in probabilities
    ]

    return {
        "xg_home": xh,
        "xg_away": xa,
        "probabilities": probabilities,
        "scores": score_matrix,
        "stats": stats
    }


# ==================================================
# 8. GOAL MARKETS
# ==================================================

def goal_markets(scores):
    total_goals = [
        (hg + ag, probability)
        for hg, ag, probability in scores
    ]

    markets = {}

    for line in [1.5, 2.5, 3.5]:
        over = sum(
            probability
            for goals, probability in total_goals
            if goals > line
        )

        markets[f"Over {line}"] = over
        markets[f"Under {line}"] = 1 - over

    btts_yes = sum(
        probability
        for hg, ag, probability in scores
        if hg > 0 and ag > 0
    )

    markets["BTTS Yes"] = btts_yes
    markets["BTTS No"] = 1 - btts_yes

    return markets


def first_half_markets(xh, xa):
    home_first = poisson_distribution(xh * 0.45, 8)
    away_first = poisson_distribution(xa * 0.45, 8)

    total = []

    for hg in range(9):
        for ag in range(9):
            total.append(
                (hg + ag, home_first[hg] * away_first[ag])
            )

    over05 = sum(
        p for goals, p in total if goals >= 1
    )

    over15 = sum(
        p for goals, p in total if goals >= 2
    )

    return {
        "First-half Over 0.5": over05,
        "First-half Over 1.5": over15,
        "First-half Under 1.5": 1 - over15
    }


def percent(value):
    return f"{value * 100:.1f}%"


# ==================================================
# 9. DATA QUALITY CONTROL
# ==================================================

def assess_data_quality(data, home, away):
    data = validate_database(data)

    home_matches = data[
        (data["home_team"] == home) |
        (data["away_team"] == home)
    ]

    away_matches = data[
        (data["home_team"] == away) |
        (data["away_team"] == away)
    ]

    home_venue = data[data["home_team"] == home]
    away_venue = data[data["away_team"] == away]

    latest_date = data["date"].max()
    today = pd.Timestamp.today().normalize()

    if pd.isna(latest_date):
        days_old = None
    else:
        days_old = (today - latest_date.normalize()).days

    score = 0
    warnings = []

    if len(data) >= 100:
        score += 1
    else:
        warnings.append("Limited competition database.")

    if len(home_matches) >= 8:
        score += 1
    else:
        warnings.append(f"{home} has a small overall match sample.")

    if len(away_matches) >= 8:
        score += 1
    else:
        warnings.append(f"{away} has a small overall match sample.")

    if len(home_venue) >= 4:
        score += 1
    else:
        warnings.append(f"Limited home-match data for {home}.")

    if len(away_venue) >= 4:
        score += 1
    else:
        warnings.append(f"Limited away-match data for {away}.")

    if days_old is not None and 0 <= days_old <= 21:
        score += 1
    else:
        warnings.append("Database freshness is not satisfactory.")

    if score >= 5:
        rating = "GOOD"
    elif score >= 3:
        rating = "MODERATE"
    else:
        rating = "LOW"

    return {
        "rating": rating,
        "score": score,
        "home_matches": len(home_matches),
        "away_matches": len(away_matches),
        "home_venue": len(home_venue),
        "away_venue": len(away_venue),
        "days_old": days_old,
        "warnings": warnings
    }


# ==================================================
# 10. FINAL VERDICT CONTROL
# ==================================================

def get_verdict(probabilities, quality):
    ordered = sorted(probabilities, reverse=True)
    gap = ordered[0] - ordered[1]

    if quality["rating"] == "LOW":
        return (
            "PROVISIONAL ONLY",
            "LOW DATA CONFIDENCE. MFI will not issue a strong "
            "or moderate lean with this limited sample."
        )

    if ordered[0] >= 0.55 and gap >= 0.15:
        return (
            "STRONG MODEL LEAN",
            "The leading outcome has a clear statistical advantage. "
            "This is still a probability estimate, not a guarantee."
        )

    if ordered[0] >= 0.43 and gap >= 0.08:
        return (
            "MODERATE MODEL LEAN",
            "The model shows an advantage, but uncertainty remains."
        )

    return (
        "UNCERTAIN / BALANCED",
        "The model does not find a sufficiently clear advantage."
    )


# ==================================================
# 11. LOAD DATABASE AND DISPLAY WEBSITE
# ==================================================

try:
    with st.spinner("Loading MFI football databases..."):
        domestic_data, domestic_errors = load_domestic()
        european_data, european_errors = load_european()

    frames = []

    if not domestic_data.empty:
        frames.append(domestic_data)

    if not european_data.empty:
        frames.append(european_data)

    if frames:
        data = validate_database(
            pd.concat(frames, ignore_index=True)
        )
        database_source = "Online football databases"

    else:
        data = load_local_database()
        database_source = "Local CSV database"

    if data.empty:
        st.error(
            "MFI could not load a usable football database. "
            "Please try again later or check the data sources."
        )
        st.stop()

    st.success(
        f"Database loaded: {len(data)} completed matches | "
        f"{data['competition'].nunique()} competitions"
    )

    st.caption(f"Database source: {database_source}")

    with st.expander("Database loading information"):
        st.write("Domestic competitions:", len(domestic_data))
        st.write("European competitions:", len(european_data))

        if domestic_errors:
            st.write("Unavailable domestic files:", domestic_errors)

        if european_errors:
            st.write("Unavailable European files:", european_errors)

    # --------------------------------------------------
    # COMPETITION SELECTION
    # --------------------------------------------------

    competitions = sorted(
        data["competition"].dropna().unique()
    )

    if not competitions:
        st.error("No competitions are available.")
        st.stop()

    competition = st.selectbox(
        "Select competition",
        competitions
    )

    league_data = validate_database(
        data[data["competition"] == competition]
    )

    teams = sorted(
        set(league_data["home_team"].unique()) |
        set(league_data["away_team"].unique())
    )

    st.info(
        f"{competition}: {len(league_data)} completed matches | "
        f"{len(teams)} teams"
    )

    if len(teams) < 2:
        st.warning(
            "This competition does not have enough teams for analysis."
        )
        st.stop()

    # --------------------------------------------------
    # TEAM SELECTION
    # --------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        home = st.selectbox(
            "Select home team",
            teams
        )

    away_options = [
        team for team in teams if team != home
    ]

    with col2:
        away = st.selectbox(
            "Select away team",
            away_options
        )

    # --------------------------------------------------
    # ANALYSE MATCH
    # --------------------------------------------------

    if st.button(
        "ANALYSE MATCH",
        use_container_width=True,
        type="primary"
    ):

        with st.spinner("MFI is analysing the selected match..."):

            result = predict(
                league_data,
                home,
                away
            )

            quality = assess_data_quality(
                league_data,
                home,
                away
            )

        probabilities = result["probabilities"]
        scores = result["scores"]

        xh = result["xg_home"]
        xa = result["xg_away"]

        names = [
            "HOME WIN",
            "DRAW",
            "AWAY WIN"
        ]

        prediction = names[
            probabilities.index(max(probabilities))
        ]

        verdict, verdict_explanation = get_verdict(
            probabilities,
            quality
        )

        st.divider()
        st.header(f"{home} vs {away}")

        # --------------------------------------------------
        # DATA QUALITY
        # --------------------------------------------------

        st.subheader("MFI data quality")

        st.metric(
            "Data confidence",
            quality["rating"],
            f'{quality["score"]}/6 checks passed'
        )

        q1, q2 = st.columns(2)

        with q1:
            st.write(f"**{home}**")
            st.write(
                f'Total matches: {quality["home_matches"]}'
            )
            st.write(
                f'Home matches: {quality["home_venue"]}'
            )

        with q2:
            st.write(f"**{away}**")
            st.write(
                f'Total matches: {quality["away_matches"]}'
            )
            st.write(
                f'Away matches: {quality["away_venue"]}'
            )

        if quality["days_old"] is not None:
            st.write(
                f'Database freshness: {quality["days_old"]} days'
            )
        else:
            st.write("Database freshness: unavailable")

        for warning in quality["warnings"]:
            st.warning(warning)

        st.caption(
            "Data confidence measures database coverage and freshness. "
            "It does not measure historical prediction accuracy."
        )

        st.divider()

        # --------------------------------------------------
        # EXPECTED GOALS
        # --------------------------------------------------

        st.subheader("1. Expected goals")

        c1, c2 = st.columns(2)

        c1.metric(home, f"{xh:.2f}")
        c2.metric(away, f"{xa:.2f}")

        # --------------------------------------------------
        # MATCH OUTCOME
        # --------------------------------------------------

        st.subheader("2. Match outcome probabilities")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Home win",
            percent(probabilities[0])
        )

        c2.metric(
            "Draw",
            percent(probabilities[1])
        )

        c3.metric(
            "Away win",
            percent(probabilities[2])
        )

        # --------------------------------------------------
        # GOAL MARKETS
        # --------------------------------------------------

        st.subheader("3. Goal probabilities")

        markets = goal_markets(scores)

        for market in [
            "Over 1.5", "Under 1.5",
            "Over 2.5", "Under 2.5",
            "Over 3.5", "Under 3.5"
        ]:
            st.write(
                f"**{market}:** {percent(markets[market])}"
            )

        # --------------------------------------------------
        # BTTS
        # --------------------------------------------------

        st.subheader("4. Both teams to score")

        c1, c2 = st.columns(2)

        c1.metric(
            "BTTS Yes",
            percent(markets["BTTS Yes"])
        )

        c2.metric(
            "BTTS No",
            percent(markets["BTTS No"])
        )

        # --------------------------------------------------
        # DOUBLE CHANCE
        # --------------------------------------------------

        st.subheader("5. Double chance")

        st.write(
            f"**1X:** {percent(probabilities[0] + probabilities[1])}"
        )

        st.write(
            f"**X2:** {percent(probabilities[1] + probabilities[2])}"
        )

        st.write(
            f"**12:** {percent(probabilities[0] + probabilities[2])}"
        )

        # --------------------------------------------------
        # CORRECT SCORES
        # --------------------------------------------------

        st.subheader("6. Most likely correct scores")

        top_scores = sorted(
            scores,
            key=lambda item: item[2],
            reverse=True
        )[:5]

        for hg, ag, probability in top_scores:
            st.write(
                f"**{hg} - {ag}:** {percent(probability)}"
            )

        # --------------------------------------------------
        # FIRST HALF
        # --------------------------------------------------

        st.subheader("7. First-half estimates")

        first_half = first_half_markets(xh, xa)

        for market, probability in first_half.items():
            st.write(
                f"**{market}:** {percent(probability)}"
            )

        st.caption(
            "First-half figures are estimates using 45% of full-match "
            "expected goals. They are not calculated from actual "
            "first-half match records."
        )

        # --------------------------------------------------
        # RECENT FORM
        # --------------------------------------------------

        st.subheader("8. Recent team form")

        stats = result["stats"]

        c1, c2 = st.columns(2)

        for column, team in [
            (c1, home),
            (c2, away)
        ]:
            with column:
                st.write(f"**{team}**")

                team_stats = stats[team]
                form = team_stats["form"]

                st.write(
                    f'Matches available: {len(form)}'
                )

                st.write(
                    "Recent results: " + " - ".join(form)
                    if form else "Recent form unavailable"
                )

                if team_stats["scored"] is not None:
                    st.write(
                        f'Recent goals scored: '
                        f'{team_stats["scored"]:.2f}'
                    )

                if team_stats["conceded"] is not None:
                    st.write(
                        f'Recent goals conceded: '
                        f'{team_stats["conceded"]:.2f}'
                    )

        # --------------------------------------------------
        # FINAL VERDICT
        # --------------------------------------------------

        st.divider()

        st.subheader("9. Final MFI verdict")

        st.header(prediction)

        if quality["rating"] == "LOW":
            st.warning(
                "LOW DATA CONFIDENCE: This prediction is provisional. "
                "MFI cannot issue a strong or moderate lean with this sample."
            )

        elif verdict == "STRONG MODEL LEAN":
            st.success(verdict)

        elif verdict == "MODERATE MODEL LEAN":
            st.info(verdict)

        else:
            st.warning(verdict)

        st.write(verdict_explanation)

        st.caption(
            "MFI is an experimental statistical model. "
            "Probabilities are estimates, not guarantees. "
            "The model currently does not include verified injury reports, "
            "confirmed lineups, or a dedicated head-to-head adjustment."
        )

    # --------------------------------------------------
    # FOOTER
    # --------------------------------------------------

    st.divider()

    st.caption(
        "© Markus Football Intelligence | MFI"
    )

except Exception as error:
    st.error(
        "MFI could not complete this operation."
    )

    st.write(
        "Technical information:",
        str(error)
    )

    st.info(
        "Please check the database connection and try again. "
        "Your website has been protected from displaying an incomplete analysis."
    )
