import pandas as pd
import numpy as np
from scipy.stats import poisson
from datetime import datetime

# 1. LEAGUE CODES FROM FOOTBALL-DATA.CO.UK (Add more codes as needed)
# E0 = Premier League, SP1 = La Liga, D1 = Bundesliga, I1 = Serie A, F1 = Ligue 1
LEAGUES = {
    'Premier League': 'E0',
    'Championship': 'E1',
    'La Liga': 'SP1',
    'Bundesliga': 'D1',
    'Serie A': 'I1',
    'Ligue 1': 'F1',
    'Eredivisie': 'N1',
    'Primeira Liga': 'P1',
    'Super Lig': 'T1'
}

# Seasons to pull (e.g., 2526 = 2025/26, 2627 = 2026/27)
SEASONS = ['2526', '2627']


def load_all_leagues(leagues_dict, seasons_list):
    all_dfs = []
    for league_name, code in leagues_dict.items():
        for season in seasons_list:
            url = f"https://football-data.co.uk{season}/{code}.csv"
            try:
                df = pd.read_csv(url, encoding='latin1')
                required_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
                if all(col in df.columns for col in required_cols):
                    df = df[required_cols].dropna()
                    df['League'] = league_name
                    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
                    df = df.dropna(subset=['Date'])
                    all_dfs.append(df)
            except Exception as e:
                print(f"Skipping {league_name} ({season}): {e}")

    if not all_dfs:
        raise ValueError("No league data could be loaded. Check your internet connection or season codes.")

    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df['FTHG'] = full_df['FTHG'].astype(float)
    full_df['FTAG'] = full_df['FTAG'].astype(float)
    return full_df


def build_league_model(df, league_name, half_life_days=180):
    league_df = df[df['League'] == league_name].copy()
    if league_df.empty:
        raise ValueError(f"No data found for league: {league_name}")

    # Apply exponential time-decay so recent matches carry more weight
    latest_date = league_df['Date'].max()
    days_ago = (latest_date - league_df['Date']).dt.days
    decay_rate = np.log(2) / half_life_days
    league_df['Weight'] = np.exp(-decay_rate * days_ago)

    # Weighted league averages
    total_weight = league_df['Weight'].sum()
    avg_home_goals = (league_df['FTHG'] * league_df['Weight']).sum() / total_weight
    avg_away_goals = (league_df['FTAG'] * league_df['Weight']).sum() / total_weight

    # Weighted team stats
    teams = sorted(set(league_df['HomeTeam']).union(set(league_df['AwayTeam'])))
    strengths = {}

    for team in teams:
        h_games = league_df[league_df['HomeTeam'] == team]
        a_games = league_df[league_df['AwayTeam'] == team]

        # Fallback to league average (1.0) if a newly promoted team has < 3 games
        if len(h_games) < 3 or len(a_games) < 3:
            strengths[team] = {'HomeAttack': 1.0, 'HomeDefense': 1.0, 'AwayAttack': 1.0, 'AwayDefense': 1.0}
            continue

        h_w = h_games['Weight'].sum()
        a_w = a_games['Weight'].sum()

        home_scored = (h_games['FTHG'] * h_games['Weight']).sum() / h_w
        home_conceded = (h_games['FTAG'] * h_games['Weight']).sum() / h_w
        away_scored = (a_games['FTAG'] * a_games['Weight']).sum() / a_w
        away_conceded = (a_games['FTHG'] * a_games['Weight']).sum() / a_w

        strengths[team] = {
            'HomeAttack': home_scored / avg_home_goals,
            'HomeDefense': home_conceded / avg_away_goals,
            'AwayAttack': away_scored / avg_away_goals,
            'AwayDefense': away_conceded / avg_home_goals
        }

    return strengths, avg_home_goals, avg_away_goals


def predict_match(df, league_name, home_team, away_team, margin=1.055, max_goals=10):
    strengths, avg_h, avg_a = build_league_model(df, league_name)

    if home_team not in strengths or away_team not in strengths:
        available = list(strengths.keys())
        raise ValueError(f"Team not found. Available teams in {league_name}: {available}")

    home_xg = strengths[home_team]['HomeAttack'] * strengths[away_team]['AwayDefense'] * avg_h
    away_xg = strengths[away_team]['AwayAttack'] * strengths[home_team]['HomeDefense'] * avg_a

    # Scoreline probability matrix
    home_probs = [poisson.pmf(i, home_xg) for i in range(max_goals + 1)]
    away_probs = [poisson.pmf(j, away_xg) for j in range(max_goals + 1)]
    matrix = np.outer(home_probs, away_probs)

    # Normalize matrix so total probability equals exactly 1.0
    matrix /= np.sum(matrix)

    home_win = np.sum(np.tril(matrix, -1))
    draw = np.sum(np.diag(matrix))
    away_win = np.sum(np.triu(matrix, 1))

    over_25 = sum(matrix[i, j] for i in range(max_goals + 1) for j in range(max_goals + 1) if i + j > 2.5)
    btts_yes = sum(matrix[i, j] for i in range(1, max_goals + 1) for j in range(1, max_goals + 1))

    def to_odds(prob):
        prob = max(prob, 1e-6)  # Prevent division by zero
        return round((1.0 / prob) / margin, 2)

    return {
        'League': league_name,
        'Match': f"{home_team} vs {away_team}",
        'Expected Goals': f"{home_xg:.2f} - {away_xg:.2f}",
        '1 (Home)': to_odds(home_win),
        'X (Draw)': to_odds(draw),
        '2 (Away)': to_odds(away_win),
        'Over 2.5': to_odds(over_25),
        'Under 2.5': to_odds(1.0 - over_25),
        'BTTS Yes': to_odds(btts_yes),
        'BTTS No': to_odds(1.0 - btts_yes)
    }


if __name__ == "__main__":
    print("Downloading live league data...")
    match_data = load_all_leagues(LEAGUES, SEASONS)
    print(f"Loaded {len(match_data)} matches across {len(LEAGUES)} leagues.\n")

    # Example prediction
    result = predict_match(match_data, 'Premier League', 'Arsenal', 'Liverpool', margin=1.055)
    for k, v in result.items():
        print(f"{k}: {v}")
