from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from src.config import GOALIE_RANKINGS_PATH, TEST_PREDICTIONS_PATH
from src.utils import restore_accented_names

# Minimum games played required to qualify for goalie leaderboards
MIN_GAMES_PLAYED = 8


def compute_goalie_metrics(df: pd.DataFrame, min_games: int = MIN_GAMES_PLAYED) -> pd.DataFrame:
    """Aggregates shot-level actual goals, xGA, and GSAx to the goalie level.

    Excludes empty-net shots (is_empty_net == 1) and handles missing goalie columns gracefully.
    """
    df = df.copy()

    # Check for required goalie columns
    goalie_id_col = "goalieIdForShot"
    goalie_name_col = "goalieNameForShot"

    if goalie_id_col not in df.columns or goalie_name_col not in df.columns:
        raise KeyError(
            f"Missing required goalie columns ({goalie_id_col}, {goalie_name_col}) in dataset. "
            "Ensure config.py RAW_COLUMNS and ingest.py include goalie data."
        )

    # Filter out empty-net shots (goalies are not charged/credited for empty net goals)
    if "is_empty_net" in df.columns:
        df = df[df["is_empty_net"] == 0].copy()

    # Drop rows without a valid goalie ID
    df = df.dropna(subset=[goalie_id_col]).copy()
    df[goalie_id_col] = df[goalie_id_col].astype(int)

    # Map each shot to the defending team abbreviation
    # (If the shooting team is home, the goalie is on the away team, and vice versa)
    df["goalie_team"] = np.where(df["isHomeTeam"] == 1, df["awayTeamCode"], df["homeTeamCode"])

    # Isolate Shots on Goal (SOG) for Save % calculation: event in ["GOAL", "SHOT"]
    df["is_sog"] = df["event"].isin(["GOAL", "SHOT"]).astype(int)
    df["is_goal"] = df["goal"].astype(int)
    df["sog_faced"] = df["is_sog"]
    df["goals_against"] = df["is_goal"]

    # Estimate games played: count unique games (game_id) each goalie appeared in
    goalie_stats = (
        df.groupby(goalie_id_col, as_index=False)
        .agg(
            goalieName=(goalie_name_col, "last"),
            team=("goalie_team", lambda s: "/".join(dict.fromkeys(s))),
            games_played=("game_id", "nunique"),
            sog_faced=("sog_faced", "sum"),
            goals_against=("goals_against", "sum"),
            xGoalsAgainst=("xg", "sum"),
        )
    )

    # Rename or alias columns as requested
    goalie_stats["xga"] = goalie_stats["xGoalsAgainst"]
    
    # GSAx (Goals Saved Expected) = xGA - Goals Against
    # Positive means the goalie saved more goals than expected.
    goalie_stats["GoalsSavedAbovex"] = goalie_stats["xGoalsAgainst"] - goalie_stats["goals_against"]
    goalie_stats["gsax"] = goalie_stats["GoalsSavedAbovex"]

    # Save % (SV%) = (SOG - GA) / SOG
    goalie_stats["sv_pct"] = np.where(
        goalie_stats["sog_faced"] > 0,
        (goalie_stats["sog_faced"] - goalie_stats["goals_against"]) / goalie_stats["sog_faced"],
        0.0
    ) * 100.0

    # Filter out goalies below the minimum games played threshold
    qualified = goalie_stats[goalie_stats["games_played"] >= min_games].copy()

    # Restore official NHL UTF-8 accented names if needed
    qualified = restore_accented_names(qualified, id_col=goalie_id_col, name_col="goalieName")

    # Sort from highest GSAx (best shot-stoppers) to lowest
    qualified = qualified.sort_values(by="GoalsSavedAbovex", ascending=False).reset_index(drop=True)
    qualified.insert(0, "rank", qualified.index + 1)

    return qualified


def save_goalie_rankings(rankings: pd.DataFrame, output_path: Path = GOALIE_RANKINGS_PATH) -> None:
    """Exports qualified goalie rankings to CSV with UTF-8 encoding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:
    print(f"Loading test predictions from {TEST_PREDICTIONS_PATH}...")
    test_df = pd.read_parquet(TEST_PREDICTIONS_PATH)

    season = int(test_df["season"].iloc[0]) if "season" in test_df.columns else 2026
    rankings = compute_goalie_metrics(test_df, min_games=MIN_GAMES_PLAYED)

    save_goalie_rankings(rankings, GOALIE_RANKINGS_PATH)

    display_cols = [
        "rank",
        "goalieName",
        "team",
        "games_played",
        "sog_faced",
        "goals_against",
        "xGoalsAgainst",
        "GoalsSavedAbovex",
        "sv_pct",
    ]

    print(f"\n=== {season} Top 15 Goalie Shot-Stoppers by GSAx (Min {MIN_GAMES_PLAYED} Games Played) ===")
    print(
        rankings[display_cols]
        .head(15)
        .to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    print(f"\n=== {season} Bottom 15 Goalie Shot-Stoppers by GSAx (Min {MIN_GAMES_PLAYED} Games Played) ===")
    print(
        rankings[display_cols]
        .tail(15)
        .sort_values(by="GoalsSavedAbovex", ascending=True)
        .to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    print(f"\nSaved {len(rankings):,} qualified goalie rankings to {GOALIE_RANKINGS_PATH}")


if __name__ == "__main__":
    main()