
import streamlit as st
import pandas as pd
import math
from io import BytesIO
from urllib.request import urlopen
from datetime import date

st.set_page_config(
    page_title="Markus Football Intelligence",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ MARKUS FOOTBALL INTELLIGENCE")
st.caption("MFI — Balanced Multi-Competition Prediction System")
st.divider()


# --------------------------------------------------
# COMPETITIONS
# --------------------------------------------------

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


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def clean_domestic(df, competition):
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = ["date", "hometeam", "awayteam", "fthg", "ftag"]

    if not all(c in df.columns for c in required):
        return pd.DataFrame()

    result = pd.DataFrame({
        "date": pd.to_datetime(
            df["date"], dayfirst=True, errors="coerce"
        ),
        "home_team": df["hometeam"].astype(str).str.strip(),
        "away_team": df["awayteam"].astype(str).str.strip(),
        "home_goals": pd.to_numeric(df["fthg"], errors="coerce"),
        "away_goals": pd.to_numeric(df["ftag"], errors="coerce"),
        "competition": competition
    })

    return result.dropna(
        subset=["date", "home_goals", "away_goals"]
    )


def clean_uefa(df, competition):
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = ["date", "home", "away", "ft_home", "ft_away"]

    if not all(c in df.columns for c in required):
        return pd.DataFrame()

    result = pd.DataFrame({
        "date": pd.to_datetime(df["date"], errors="coerce"),
        "home_team": df["home"].astype(str).str.strip(),
        "away_team": df["away"].astype(str).str.strip(),
        "home_goals": pd.to_numeric(df["ft_home"], errors="coerce"),
        "away_goals": pd.to_numeric(df["ft_away"], errors="coerce"),
        "competition": competition
    })

    return result.dropna(
        subset=["date", "home_goals", "away_goals"]
    )


# --------------------------------------------------
# LOAD DOMESTIC DATA
# --------------------------------------------------

@st.cache_data(ttl=21600, show_spinner=False)
def load_domestic():
    frames = []
    errors = []

    for competition, code in DOMESTIC_LEAGUES.items():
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

                cleaned = clean_domestic(raw, competition)

                if not cleaned.empty:
                    cleaned["season"] = season
                    frames.append(cleaned)

            except Exception:
                errors.append(f"{competition} {season}")

    if frames:
        return pd.concat(frames, ignore_index=True), errors

    return pd.DataFrame(), errors


# --------------------------------------------------
# LOAD EUROPEAN DATA
# --------------------------------------------------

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
            with urlopen(url, timeout=20) as response:
                content = response.read()

            raw = pd.read_csv(
                BytesIO(content),
                encoding="utf-8"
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
        return pd.concat(frames, ignore_index=True), errors

    return pd.DataFrame(), errors


# --------------------------------------------------
# OPTIONAL LOCAL DATABASE
# --------------------------------------------------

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
            df["date"], dayfirst=True, errors="coerce"
        )

        df["home_goals"] = pd.to_numeric(
            df["home_goals"], errors="coerce"
        )

        df["away_goals"] = pd.to_numeric(
            df["away_goals"], errors="coerce"
        )

        df = df.dropna(
            subset=["date", "home_goals", "away_goals"]
        )

        if "competition" not in df.columns:
            df["competition"] = "Existing database"

        return df

    except Exception:
        return pd.DataFrame()


# --------------------------------------------------
# MODEL ENGINE
# --------------------------------------------------

def weighted_average(values, half_life=8):
    values = list(values)

    if not values:
        return None

    ages = range(len(values) - 1, -1, -1)

    weights = [
        0.5 ** (age / half_life)
        for age in ages
    ]

    return sum(
        value * weight
        for value, weight in zip(values, weights)
    ) / sum(weights)


def build_stats(data):
    data = data.sort_values("date").copy()

    avg_h = data.home_goals.mean()
    avg_a = data.away_goals.mean()

    league_avg = (avg_h + avg_a) / 2

    stats = {}

    teams = set(data.home_team) | set(data.away_team)

    for team in teams:
        home = data[data.home_team == team]
        away = data[data.away_team == team]

        def strength(rate, average, games):
            if rate is None or average <= 0:
                return 1.0

            reliability = games / (games + 5)

            return 1 + reliability * (rate / average - 1)

        ha = weighted_average(home.home_goals)
        hd = weighted_average(home.away_goals)

        aa = weighted_average(away.away_goals)
        ad = weighted_average(away.home_goals)

        recent = data[
            (data.home_team == team) |
            (data.away_team == team)
        ].tail(5)

        scored = []
        conceded = []
        results = []

        for _, match in recent.iterrows():
            if match.home_team == team:
                gf = match.home_goals
                ga = match.away_goals
            else:
                gf = match.away_goals
                ga = match.home_goals

            scored.append(gf)
            conceded.append(ga)

            if gf > ga:
                results.append("W")
            elif gf == ga:
                results.append("D")
            else:
                results.append("L")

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
            "DF": defence_form,
            "form": results,
            "scored": rs,
            "conceded": rc
        }

    return stats, avg_h, avg_a


def poisson(lam, goals):
    return math.exp(-lam) * lam ** goals / math.factorial(goals)


def poisson_distribution(lam, maximum=10):
    values = [poisson(lam, g) for g in range(maximum + 1)]
    total = sum(values)

    return [v / total for v in values]


def predict(data, home, away):
    stats, avg_h, avg_a = build_stats(data)

    h = stats[home]
    a = stats[away]

    xh = avg_h * h["HA"] * a["AD"] * h["AF"] * a["DF"]
    xa = avg_a * a["AA"] * h["HD"] * a["AF"] * h["DF"]

    xh = max(0.1, min(xh, 5))
    xa = max(0.1, min(xa, 5))

    home_dist = poisson_distribution(xh)
    away_dist = poisson_distribution(xa)

    score_matrix = []

    for hg in range(11):
        for ag in range(11):
            probability = home_dist[hg] * away_dist[ag]
            score_matrix.append((hg, ag, probability))

    raw_home = sum(p for hg, ag, p in score_matrix if hg > ag)
    raw_draw = sum(p for hg, ag, p in score_matrix if hg == ag)
    raw_away = sum(p for hg, ag, p in score_matrix if hg < ag)

    probabilities = [
        max(v, 1e-12) ** (1 / 1.2)
        for v in [raw_home, raw_draw, raw_away]
    ]

    total = sum(probabilities)
    probabilities = [v / total for v in probabilities]

    return {
        "xg_home": xh,
        "xg_away": xa,
        "probabilities": probabilities,
        "scores": score_matrix,
        "stats": stats
    }


# --------------------------------------------------
# GOAL MARKETS
# --------------------------------------------------

def goal_markets(scores):
    total_goals = [
        (hg + ag, p)
        for hg, ag, p in scores
    ]

    markets = {}

    for line in [1.5, 2.5, 3.5]:
        over = sum(p for goals, p in total_goals if goals > line)

        markets[f"Over {line}"] = over
        markets[f"Under {line}"] = 1 - over

    btts_yes = sum(
        p for hg, ag, p in scores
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

    over05 = sum(p for goals, p in total if goals >= 1)
    over15 = sum(p for goals, p in total if goals >= 2)

    return {
        "First-half Over 0.5": over05,
        "First-half Over 1.5": over15,
        "First-half Under 1.5": 1 - over15
    }


def percent(value):
    return f"{value * 100:.1f}%"


# --------------------------------------------------
# DATA QUALITY
# --------------------------------------------------

def assess_data_quality(data, home, away):
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"])

    today = pd.Timestamp.today().normalize()

    home_matches = data[
        (data.home_team == home) |
        (data.away_team == home)
    ]

    away_matches = data[
        (data.home_team == away) |
        (data.away_team == away)
    ]

    home_venue = data[data.home_team == home]
    away_venue = data[data.away_team == away]

    latest_date = data["date"].max()

    if pd.isna(latest_date):
        days_old = None
    else:
        days_old = (today - latest_date.normalize()).days

    home_count = len(home_matches)
    away_count = len(away_matches)
    home_venue_count = len(home_venue)
    away_venue_count = len(away_venue)

    score = 0
    warnings = []

    if len(data) >= 100:
        score += 1
    else:
        warnings.append("Limited competition database.")

    if home_count >= 8:
        score += 1
    else:
        warnings.append(f"{home} has a small match sample.")

    if away_count >= 8:
        score += 1
    else:
        warnings.append(f"{away} has a small match sample.")

    if home_venue_count >= 4:
        score += 1
    else:
        warnings.append(f"Limited home data for {home}.")

    if away_venue_count >= 4:
        score += 1
    else:
        warnings.append(f"Limited away data for {away}.")

    if days_old is not None and 0 <= days_old <= 21:
        score += 1
    else:
        warnings.append("Competition data may be outdated or unavailable.")

    if score >= 5:
        rating = "GOOD"
    elif score >= 3:
        rating = "MODERATE"
    else:
        rating = "LOW"

    return {
        "rating": rating,
        "score": score,
        "home_matches": home_count,
        "away_matches": away_count,
        "home_venue": home_venue_count,
        "away_venue": away_venue_count,
        "days_old": days_old,
        "warnings": warnings
    }


# --------------------------------------------------
# DISPLAY ANALYSIS
# --------------------------------------------------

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
        data = pd.concat(frames, ignore_index=True)
    else:
        data = load_local_database()

    if data.empty:
        st.error("No football database could be loaded.")
        st.stop()

    st.success(
        f"MFI database loaded: {len(data)} matches | "
        f"{data.competition.nunique()} competitions"
    )

    st.caption(
        "Domestic source: Football-Data.co.uk | "
        "European source: open-matchday"
    )

    if domestic_errors or european_errors:
        with st.expander("Database loading information"):
            if domestic_errors:
                st.write("Domestic files unavailable:", domestic_errors)

            if european_errors:
                st.write("European files unavailable:", european_errors)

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
        f"{competition}: {len(league_data)} completed matches | "
        f"{len(teams)} teams"
    )

    if len(teams) < 2:
        st.warning("Not enough teams in this competition.")
        st.stop()

    home = st.selectbox("Select home team", teams)

    away_options = [team for team in teams if team != home]

    away = st.selectbox("Select away team", away_options)

    # --------------------------------------------------
    # ANALYSE MATCH BUTTON
    # --------------------------------------------------

    if st.button("ANALYSE MATCH", use_container_width=True):

        result = predict(league_data, home, away)

        quality = assess_data_quality(league_data, home, away)

        probabilities = result["probabilities"]
        scores = result["scores"]

        xh = result["xg_home"]
        xa = result["xg_away"]

        names = ["HOME WIN", "DRAW", "AWAY WIN"]

        prediction = names[
            probabilities.index(max(probabilities))
        ]

        st.divider()

        # DATA QUALITY

        st.subheader("MFI DATA QUALITY")

        st.metric(
            "Data Confidence",
            quality["rating"],
            f'{quality["score"]}/6 quality checks passed'
        )

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"**{home}**")
            st.write(f'Total matches: {quality["home_matches"]}')
            st.write(f'Home matches: {quality["home_venue"]}')

        with col2:
            st.write(f"**{away}**")
            st.write(f'Total matches: {quality["away_matches"]}')
            st.write(f'Away matches: {quality["away_venue"]}')

        if quality["days_old"] is not None:
            st.write(
                f'Database freshness: {quality["days_old"]} days'
            )
        else:
            st.write("Database freshness: unavailable")

        for warning in quality["warnings"]:
            st.warning(warning)

        st.caption(
            "Data Confidence measures database coverage and freshness. "
            "It is not a measure of prediction accuracy."
        )

        st.divider()

        st.header(f"{home} vs {away}")

        # 1. EXPECTED GOALS

        st.subheader("1. Expected goals")

        c1, c2 = st.columns(2)
        c1.metric(home, f"{xh:.2f}")
        c2.metric(away, f"{xa:.2f}")

        # 2. MATCH OUTCOME

        st.subheader("2. Match outcome")

        c1, c2, c3 = st.columns(3)

        c1.metric("Home win", percent(probabilities[0]))
        c2.metric("Draw", percent(probabilities[1]))
        c3.metric("Away win", percent(probabilities[2]))

        # 3. GOALS MARKET

        st.subheader("3. Goals market")

        markets = goal_markets(scores)

        for market in [
            "Over 1.5", "Under 1.5",
            "Over 2.5", "Under 2.5",
            "Over 3.5", "Under 3.5"
        ]:
            st.write(f"**{market}:** {percent(markets[market])}")

        # 4. BOTH TEAMS TO SCORE

        st.subheader("4. Both teams to score")

        c1, c2 = st.columns(2)

        c1.metric("BTTS Yes", percent(markets["BTTS Yes"]))
        c2.metric("BTTS No", percent(markets["BTTS No"]))

        # 5. DOUBLE CHANCE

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

        # 6. CORRECT SCORES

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

        # 7. FIRST-HALF ESTIMATES

        st.subheader("7. First-half goal estimates")

        first_half = first_half_markets(xh, xa)

        for market, probability in first_half.items():
            st.write(f"**{market}:** {percent(probability)}")

        st.caption(
            "First-half estimates use 45% of full-match expected goals. "
            "They are model estimates, not observed first-half data."
        )

        # 8. RECENT FORM

        st.subheader("8. Recent team form")

        stats = result["stats"]

        c1, c2 = st.columns(2)

        for column, team in [(c1, home), (c2, away)]:
            with column:
                st.write(f"**{team}**")

                form = stats[team]["form"]

                st.write(
                    "Last five: " + " - ".join(form)
                    if form else "Recent form unavailable"
                )

                if stats[team]["scored"] is not None:
                    st.write(
                        f'Recent goals scored: '
                        f'{stats[team]["scored"]:.2f}'
                    )

                if stats[team]["conceded"] is not None:
                    st.write(
                        f'Recent goals conceded: '
                        f'{stats[team]["conceded"]:.2f}'
                    )

        # 9. FINAL VERDICT

        st.divider()

        st.subheader("9. Final MFI verdict")

        st.header(prediction)

        ordered = sorted(probabilities, reverse=True)
        gap = ordered[0] - ordered[1]

  if quality["rating"] == "LOW":
    st.warning(
        "LOW DATA CONFIDENCE: This prediction is provisional. "
        "MFI cannot issue a strong or moderate lean with this sample."
    )

elif ordered[0] >= 0.55 and gap >= 0.15:
    st.success("Strong model lean")

elif ordered[0] >= 0.43 and gap >= 0.08:
    st.info("Moderate model lean")

else:
    st.warning("Uncertain / balanced match")

        st.caption(
            "MFI is an experimental statistical model. "
            "Probabilities are estimates, not guarantees. "
            "Correct-score and goal-market probabilities are "
            "based on the Poisson score model."
        )

    st.divider()

    st.caption(
        "© Markus Football Intelligence | MFI"
    )

except Exception as e:
    st.error(f"MFI database error: {e}")
