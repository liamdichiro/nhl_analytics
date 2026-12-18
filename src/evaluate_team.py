from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from src.config import TEAM_RANKINGS_PATH, TEST_PREDICTIONS_PATH


def compute_team_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates shot-level predictions to compute team-level xGF, xGA, and net GAE.

    - Offense (xGF / GF): shots taken by each team.
    - Defense (xGA / GA): shots faced by each team (excluding empty-net shots for fairness).
    """
    df = df.copy()

    # 1. Determine shooting team and defending team for every shot
    df["shooting_team"] = np.where(df["isHomeTeam"] == 1, df["homeTeamCode"], df["awayTeamCode"])
    df["defending_team"] = np.where(df["isHomeTeam"] == 1, df["awayTeamCode"], df["homeTeamCode"])

    # 2. Offensive Aggregations (xGF & GF)
    offense = (
        df.groupby("shooting_team", as_index=False)
        .agg(
            shots_for=("goal", "count"),
            goals_for=("goal", "sum"),
            xGF=("xg", "sum"),
        )
        .rename(columns={"shooting_team": "team"})
    )

    # 3. Defensive Aggregations (xGA & GA) - Exclude empty-net shots against
    def_df = df.copy()
    if "is_empty_net" in def_df.columns:
        def_df = def_df[def_df["is_empty_net"] == 0]

    defense = (
        def_df.groupby("defending_team", as_index=False)
        .agg(
            shots_against=("goal", "count"),
            goals_against=("goal", "sum"),
            xGA=("xg", "sum"),
        )
        .rename(columns={"defending_team": "team"})
    )

    # 4. Merge offense and defense
    teams = pd.merge(offense, defense, on="team", how="inner")

    # 5. Compute Differential / Net Metrics
    # Offensive GAE (Finishing Talent): Actual Goals For - Expected Goals For
    teams["off_gae"] = teams["goals_for"] - teams["xGF"]

    # Defensive GAE (Goalie / Defensive Suppression): xGA - Goals Against (Positive = prevented more goals than expected)
    teams["def_gsax"] = teams["xGA"] - teams["goals_against"]

    # Net GAE / Total Team Value: xGF - xGA (or net goal differential vs net expected)
    teams["net_xg"] = teams["xGF"] - teams["xGA"]
    teams["net_goals"] = teams["goals_for"] - teams["goals_against"]
    teams["net_gae"] = teams["net_goals"] - teams["net_xg"]

    # Sort by Net xG or Net GAE descending
    teams = teams.sort_values(by="net_xg", ascending=False).reset_index(drop=True)
    teams.insert(0, "rank", teams.index + 1)

    return teams


def save_team_rankings(rankings: pd.DataFrame, output_path: Path = TEAM_RANKINGS_PATH) -> None:
    """Exports team rankings to CSV with UTF-8 encoding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:
    print(f"Loading test predictions from {TEST_PREDICTIONS_PATH}...")
    test_df = pd.read_parquet(TEST_PREDICTIONS_PATH)

    season = int(test_df["season"].iloc[0]) if "season" in test_df.columns else 2026
    rankings = compute_team_metrics(test_df)

    save_team_rankings(rankings, TEAM_RANKINGS_PATH)

    display_cols = [
        "rank",
        "team",
        "shots_for",
        "goals_for",
        "xGF",
        "off_gae",
        "shots_against",
        "goals_against",
        "xGA",
        "def_gsax",
        "net_xg",
    ]

    print(f"\n=== {season} Team Expected Goals & GAE Rankings (Sorted by Net xG) ===")
    print(
        rankings[display_cols]
        .to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    print(f"\nSaved team rankings for {len(rankings)} teams to {TEAM_RANKINGS_PATH}")


if __name__ == "__main__":
    main()
