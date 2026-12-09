import math
import csv
import io
import urllib.request
import ssl

# 1. LEAGUE CODES (Add more from football-data.co.uk as needed)
LEAGUES = {
    "Premier League": "E0",
    "La Liga": "SP1",
    "Bundesliga": "D1",
    "Serie A": "I1",
    "Ligue 1": "F1"
}

SEASON = "2627"  # 2026/27 season (change to "2526" if needed)


def fetch_league_matches(league_code, season=SEASON):
    url = f"https://football-data.co.uk{season}/{league_code}.csv"
    # Bypass strict iOS SSL certificate blocks if needed
    context = ssl._create_unverified_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=context, timeout=15) as response:
        text = response.read().decode("latin1")

    reader = csv.DictReader(io.StringIO(text))
    matches = []
    for row in reader:
        if row.get("HomeTeam") and row.get("AwayTeam") and row.get("FTHG") and row.get("FTAG"):
            try:
                matches.append({
                    "home": row["HomeTeam"].strip(),
                    "away": row["AwayTeam"].strip(),
                    "hg": float(row["FTHG"]),
                    "ag": float(row["FTAG"])
                })
            except ValueError:
                continue
    return matches


def poisson_prob(k, lam):
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def predict_match(league_name, home_team, away_team, margin=1.055):
    code = LEAGUES.get(league_name)
    if not code:
        print("Invalid league name. Choose from:", list(LEAGUES.keys()))
        return

    matches = fetch_league_matches(code)
    if not matches:
        print("No match data downloaded.")
        return

    avg_home_goals = sum(m["hg"] for m in matches) / len(matches)
    avg_away_goals = sum(m["ag"] for m in matches) / len(matches)

    home_games = [m for m in matches if m["home"] == home_team]
    away_games = [m for m in matches if m["away"] == away_team]

    if not home_games or not away_games:
        teams = sorted(set(m["home"] for m in matches))
        print(f"Team not found. Exact team names in {league_name}:")
        print(", ".join(teams))
        return

    home_attack = (sum(m["hg"] for m in home_games) / len(home_games)) / avg_home_goals
    home_defense = (sum(m["ag"] for m in home_games) / len(home_games)) / avg_away_goals
    away_attack = (sum(m["ag"] for m in away_games) / len(away_games)) / avg_away_goals
    away_defense = (sum(m["hg"] for m in away_games) / len(away_games)) / avg_home_goals

    home_xg = home_attack * away_defense * avg_home_goals
    away_xg = away_attack * home_defense * avg_away_goals

    home_win = draw = away_win = over_25 = btts_yes = 0.0

    for h in range(10):
        for a in range(10):
            p = poisson_prob(h, home_xg) * poisson_prob(a, away_xg)
            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p

            if (h + a) > 2.5:
                over_25 += p
            if h >= 1 and a >= 1:
                btts_yes += p

    def to_odds(prob):
        return round((1.0 / max(prob, 1e-6)) / margin, 2)

    print(f"\n--- {league_name}: {home_team} vs {away_team} ---")
    print(f"Projected xG: {home_xg:.2f} - {away_xg:.2f}")
    print(f"1 (Home): {to_odds(home_win)}")
    print(f"X (Draw): {to_odds(draw)}")
    print(f"2 (Away): {to_odds(away_win)}")
    print(f"Over 2.5: {to_odds(over_25)}")
    print(f"Under 2.5: {to_odds(1.0 - over_25)}")
    print(f"BTTS Yes: {to_odds(btts_yes)}")
    print(f"BTTS No: {to_odds(1.0 - btts_yes)}")


# RUN PREDICTION (Change league and teams below)
predict_match("Premier League", "Arsenal", "Liverpool", margin=1.055)
