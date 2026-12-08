"""Markus Football Intelligence (MFI) - independent Poisson model v1.

Input columns: match_date, home_team, away_team, home_goals, away_goals.
Dependencies: pandas and numpy. No bookmaker odds are used.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "match_date", "home_team", "away_team", "home_goals", "away_goals"
]


@dataclass
class FitInfo:
    matches_used: int
    teams: int
    iterations: int
    converged: bool
    latest_match: str
    half_life_days: float


class MFIError(ValueError):
    """Raised when the supplied match history cannot support a prediction."""


def prepare_matches(data: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise MFIError(f"Missing required columns: {', '.join(missing)}")

    df = data[REQUIRED_COLUMNS].copy()
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce", utc=True)
    df["home_goals"] = pd.to_numeric(df["home_goals"], errors="coerce")
    df["away_goals"] = pd.to_numeric(df["away_goals"], errors="coerce")
    df["home_team"] = df["home_team"].astype("string").str.strip()
    df["away_team"] = df["away_team"].astype("string").str.strip()
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[(df.home_team != "") & (df.away_team != "")]
    df = df[(df.home_team != df.away_team)]
    df = df[(df.home_goals >= 0) & (df.away_goals >= 0)]
    df = df[(df.home_goals % 1 == 0) & (df.away_goals % 1 == 0)]
    if df.empty:
        raise MFIError("No valid completed matches were found in the data.")
    return df.sort_values("match_date").reset_index(drop=True)


def _poisson_irls(X: np.ndarray, y: np.ndarray, weights: np.ndarray,
                  ridge: np.ndarray, max_iter: int = 100,
                  tolerance: float = 1e-8) -> tuple[np.ndarray, int, bool]:
    """Fit a weighted Poisson GLM using ridge-stabilised IRLS."""
    beta = np.zeros(X.shape[1], dtype=float)
    beta[0] = math.log(max(float(np.average(y, weights=weights)), 0.05))
    converged = False
    eye_penalty = np.diag(ridge)

    for iteration in range(1, max_iter + 1):
        eta = np.clip(X @ beta, -8.0, 5.0)
        mu = np.exp(eta)
        working_weights = weights * mu
        z = eta + (y - mu) / np.maximum(mu, 1e-9)
        lhs = X.T @ (working_weights[:, None] * X) + eye_penalty
        rhs = X.T @ (working_weights * z)
        try:
            updated = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            updated = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        if np.max(np.abs(updated - beta)) < tolerance:
            beta = updated
            converged = True
            break
        beta = updated
    return beta, iteration, converged


class MFIModel:
    """Recency-weighted, opponent-adjusted attack/defence Poisson model."""

    def __init__(self, half_life_days: float = 180.0,
                 ridge_strength: float = 1.5,
                 min_matches: int = 30):
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        self.half_life_days = float(half_life_days)
        self.ridge_strength = float(ridge_strength)
        self.min_matches = int(min_matches)
        self.teams: list[str] = []
        self.team_index: dict[str, int] = {}
        self.beta: np.ndarray | None = None
        self.fit_info: FitInfo | None = None
        self.training_data: pd.DataFrame | None = None

    def fit(self, data: pd.DataFrame) -> "MFIModel":
        df = prepare_matches(data)
        teams = sorted(set(df.home_team).union(df.away_team))
        if len(df) < self.min_matches:
            raise MFIError(
                f"Need at least {self.min_matches} valid matches; found {len(df)}."
            )
        if len(teams) < 4:
            raise MFIError("At least four different teams are required to fit MFI.")

        self.teams = teams
        self.team_index = {team: i for i, team in enumerate(teams)}
        # One reference team is omitted from attack and defence effects.
        # Columns: intercept, home advantage, attack effects, defence effects.
        n_effects = len(teams) - 1
        n_features = 2 + 2 * n_effects
        X = np.zeros((2 * len(df), n_features), dtype=float)
        y = np.empty(2 * len(df), dtype=float)

        for row_num, row in df.iterrows():
            h = self.team_index[row.home_team]
            a = self.team_index[row.away_team]
            home_row = 2 * row_num
            away_row = home_row + 1

            X[home_row, 0:2] = [1.0, 1.0]
            X[away_row, 0:2] = [1.0, 0.0]

            if h > 0:
                X[home_row, 2 + h - 1] = 1.0
                X[away_row, 2 + n_effects + h - 1] = 1.0
            if a > 0:
                X[away_row, 2 + a - 1] = 1.0
                X[home_row, 2 + n_effects + a - 1] = 1.0

            y[home_row] = float(row.home_goals)
            y[away_row] = float(row.away_goals)

        latest = df.match_date.max()
        age_days = (latest - df.match_date).dt.total_seconds().to_numpy() / 86400.0
        match_weights = np.power(0.5, np.maximum(age_days, 0.0) / self.half_life_days)
        weights = np.repeat(match_weights, 2)

        ridge = np.zeros(n_features, dtype=float)
        ridge[2:] = self.ridge_strength
        beta, iterations, converged = _poisson_irls(X, y, weights, ridge)

        self.beta = beta
        self.training_data = df
        self.fit_info = FitInfo(
            matches_used=len(df), teams=len(teams), iterations=iterations,
            converged=converged, latest_match=latest.strftime("%Y-%m-%d"),
            half_life_days=self.half_life_days
        )
        return self

    def _team_effect(self, team: str, defence: bool = False) -> float:
        if self.beta is None or team not in self.team_index:
            raise MFIError(f"{team!r} is not present in the training data.")
        index = self.team_index[team]
        if index == 0:
            return 0.0
        n_effects = len(self.teams) - 1
        column = 2 + n_effects + index - 1 if defence else 2 + index - 1
        return float(self.beta[column])

    def predict(self, home_team: str, away_team: str,
                max_goals: int = 12) -> dict[str, Any]:
        if self.beta is None or self.fit_info is None:
            raise MFIError("Fit the MFI model before requesting predictions.")
        if home_team == away_team:
            raise MFIError("Home and away teams must be different.")
        if home_team not in self.team_index:
            raise MFIError(f"No training history found for {home_team!r}.")
        if away_team not in self.team_index:
            raise MFIError(f"No training history found for {away_team!r}.")
        if max_goals < 6:
            raise ValueError("max_goals must be at least 6")

        home_eta = (self.beta[0] + self.beta[1]
                    + self._team_effect(home_team)
                    + self._team_effect(away_team, defence=True))
        away_eta = (self.beta[0]
                    + self._team_effect(away_team)
                    + self._team_effect(home_team, defence=True))
        home_xg = float(np.clip(np.exp(np.clip(home_eta, -4, 2)), 0.05, 6.0))
        away_xg = float(np.clip(np.exp(np.clip(away_eta, -4, 2)), 0.05, 6.0))

        def probs(lam: float) -> np.ndarray:
            values = np.array([
                math.exp(-lam) * lam ** g / math.factorial(g)
                for g in range(max_goals + 1)
            ], dtype=float)
            return values / values.sum()

        hp = probs(home_xg)
        ap = probs(away_xg)
        matrix = np.outer(hp, ap)
        matrix /= matrix.sum()

        home_win = float(np.tril(matrix, -1).sum())
        draw = float(np.trace(matrix))
        away_win = float(np.triu(matrix, 1).sum())
        over_25 = float(sum(matrix[h, a] for h in range(max_goals + 1)
                            for a in range(max_goals + 1) if h + a >= 3))
        btts = float(matrix[1:, 1:].sum())
        score_list = [
            {"score": f"{h}-{a}", "probability": float(matrix[h, a])}
            for h in range(max_goals + 1)
            for a in range(max_goals + 1)
        ]
        top_scores = sorted(score_list, key=lambda x: x["probability"], reverse=True)[:5]

        df = self.training_data
        home_n = int(((df.home_team == home_team)).sum())
        away_n = int(((df.away_team == away_team)).sum())
        recent_cutoff = df.match_date.max() - pd.Timedelta(days=365)
        recent_n = int((df.match_date >= recent_cutoff).sum())
        if len(df) >= 300 and home_n >= 8 and away_n >= 8 and recent_n >= 100:
            coverage = "Good data coverage"
        elif len(df) >= 100 and home_n >= 5 and away_n >= 5:
            coverage = "Moderate data coverage"
        else:
            coverage = "Limited data coverage"

        return {
            "home_team": home_team,
            "away_team": away_team,
            "home_xg": home_xg,
            "away_xg": away_xg,
            "home_probability": home_win,
            "draw_probability": draw,
            "away_probability": away_win,
            "over_2_5_probability": over_25,
            "under_2_5_probability": 1.0 - over_25,
            "btts_yes_probability": btts,
            "btts_no_probability": 1.0 - btts,
            "top_scores": top_scores,
            "data_coverage": coverage,
            "fit_info": self.fit_info,
            "probability_sum": home_win + draw + away_win,
        }


def predict_fixture(data: pd.DataFrame, home_team: str,
                    away_team: str) -> dict[str, Any]:
    """Convenience function: fit on supplied history and predict one fixture."""
    model = MFIModel().fit(data)
    return model.predict(home_team, away_team)
