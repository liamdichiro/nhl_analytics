from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TEST_PREDICTIONS_PATH

try:
    from src.config import TEAM_RANKINGS_PATH, PP_TEAM_RANKINGS_PATH
except ImportError:
    TEAM_RANKINGS_PATH = TEST_PREDICTIONS_PATH.parent.parent / "results" / "team_rankings.csv"
    PP_TEAM_RANKINGS_PATH = TEST_PREDICTIONS_PATH.parent.parent / "results" / "pp_team_rankings.csv"


def compute_team_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates shot-level predictions to the team level.

    - Scoreboard totals (`shots_for`, `goals_for`, `shots_against`, `goals_against`,
      `net_goals`) include ALL situations (including empty-net goals).
    - xG-adjacent metrics (`xGF`, `xGA`, `net_xg`, `xgf_pct`, `off_gae_non_en`,
      `def_gsax_non_en`) exclude shots taken AT an empty net (`is_empty_net == 1`),
      while keeping 6-on-5 shots taken against a defending goalie.
    """
    df = df.copy()
    is_home = df["isHomeTeam"] == 1
    df["shooting_team"] = np.where(is_home, df["homeTeamCode"], df["awayTeamCode"])
    df["defending_team"] = np.where(is_home, df["awayTeamCode"], df["homeTeamCode"])

    # 1. All-situations scoreboard totals (includes empty-net goals)
    all_for = (
        df.groupby("shooting_team", as_index=False)
        .agg(
            shots_for=("goal", "count"),
            goals_for=("goal", "sum"),
        )
        .rename(columns={"shooting_team": "team"})
    )
    all_against = (
        df.groupby("defending_team", as_index=False)
        .agg(
            shots_against=("goal", "count"),
            goals_against=("goal", "sum"),
        )
        .rename(columns={"defending_team": "team"})
    )

    # 2. Goalie-in-net process / xG metrics (excludes shots on empty net)
    non_en = df[df["is_empty_net"] == 0] if "is_empty_net" in df.columns else df
    xg_for = (
        non_en.groupby("shooting_team", as_index=False)
        .agg(
            non_en_shots_for=("goal", "count"),
            non_en_goals_for=("goal", "sum"),
            xGF=("xg", "sum"),
        )
        .rename(columns={"shooting_team": "team"})
    )
    xg_against = (
        non_en.groupby("defending_team", as_index=False)
        .agg(
            non_en_shots_against=("goal", "count"),
            non_en_goals_against=("goal", "sum"),
            xGA=("xg", "sum"),
        )
        .rename(columns={"defending_team": "team"})
    )

    teams = (
        all_for.merge(all_against, on="team", how="outer")
        .merge(xg_for, on="team", how="outer")
        .merge(xg_against, on="team", how="outer")
        .fillna(0)
    )

    # Integer columns cleanly typed after outer merge
    int_cols = [
        "shots_for",
        "goals_for",
        "shots_against",
        "goals_against",
        "non_en_shots_for",
        "non_en_goals_for",
        "non_en_shots_against",
        "non_en_goals_against",
    ]
    for col in int_cols:
        teams[col] = teams[col].astype(int)

    # Derived metrics
    teams["en_goals_for"] = teams["goals_for"] - teams["non_en_goals_for"]
    teams["en_goals_against"] = teams["goals_against"] - teams["non_en_goals_against"]
    teams["net_goals"] = teams["goals_for"] - teams["goals_against"]

    teams["net_xg"] = teams["xGF"] - teams["xGA"]
    teams["xgf_pct"] = (teams["xGF"] / (teams["xGF"] + teams["xGA"]).replace(0, np.nan)) * 100.0
    teams["off_gae_non_en"] = teams["non_en_goals_for"] - teams["xGF"]
    teams["def_gsax_non_en"] = teams["xGA"] - teams["non_en_goals_against"]
    teams["net_gae_non_en"] = teams["off_gae_non_en"] + teams["def_gsax_non_en"]

    # Sort by net_xg (highest first)
    teams = teams.sort_values(by="net_xg", ascending=False).reset_index(drop=True)
    teams.insert(0, "rank", teams.index + 1)
    return teams

def track_powerplay_goals(df: pd.DataFrame) -> pd.DataFrame:
    """Annotates shot/event dataframe with power-play flags and granular states

    strictly using skater counts and empty-net status (zero time-dependency):
    1. 6v5 (whether empty net or goalie in net) is an extra-attacker / delayed penalty situation, NOT a power play.
    2. Empty net requires >= 2 skater advantage (e.g., 6v4, 5v3).
    3. Goalie in net requires a valid numerical advantage greater than 0 that is NOT 6v5 (e.g., 5v4, 5v3, 4v3).
    4. 4v4 and 3v3 are Even Strength (excluded).
    """
    out = df.copy()
    is_home = out["isHomeTeam"] == 1

    if "shooting_skaters" not in out.columns:
        out["shooting_skaters"] = np.where(is_home, out["homeSkatersOnIce"], out["awaySkatersOnIce"])
    if "defending_skaters" not in out.columns:
        out["defending_skaters"] = np.where(is_home, out["awaySkatersOnIce"], out["homeSkatersOnIce"])

    shooting_skaters = pd.to_numeric(out["shooting_skaters"], errors="coerce").fillna(0)
    defending_skaters = pd.to_numeric(out["defending_skaters"], errors="coerce").fillna(0)
    skater_diff = shooting_skaters - defending_skaters

    # Check empty net statuses for both teams
    if "homeEmptyNet" in out.columns and "awayEmptyNet" in out.columns:
        defending_empty_net = pd.to_numeric(
            pd.Series(np.where(is_home, out["awayEmptyNet"], out["homeEmptyNet"]), index=out.index),
            errors="coerce"
        ).fillna(0).eq(1)
        shooting_empty_net = pd.to_numeric(
            pd.Series(np.where(is_home, out["homeEmptyNet"], out["awayEmptyNet"]), index=out.index),
            errors="coerce"
        ).fillna(0).eq(1)
    else:
        defending_empty_net = pd.Series(False, index=out.index)
        shooting_empty_net = pd.Series(False, index=out.index)

    any_empty_net = defending_empty_net | shooting_empty_net

    # Exclude standard 6v5 goalie-in-net entirely (extra attacker / delayed penalty)
    is_6v5 = (shooting_skaters == 6) & (defending_skaters == 5) & (~any_empty_net)

    # Rule 1 & 2 (Defending EN): Defending team pulled goalie -> needs >= 2 skater advantage (6v4, 5v3, etc.)
    defending_en_pp = defending_empty_net & (skater_diff >= 2)

    # Rule 3 (Shooting EN): Shooting team pulled goalie (e.g. 6v5 EN or 6v4 EN) -> if defending pulled goalie too, wait:
    # "if shooting team pulls goalie, you have to make sure that theres at least 2 more players for it to be pp...
    # and if the defending team pulls goalie, and shooting team now has same amount of players [or advantage], then shooting team is also on powerplay"
    # Specifically:
    # - If shooting team pulls goalie (shooting_empty_net), they need skater_diff >= 2 (e.g. 6v4) to be a PP. (6v5 with shooting goalie pulled is NOT a PP).
    # - If defending team pulls goalie (defending_empty_net), skater_diff >= 0 (equal players e.g. 5v5 EN, or advantage e.g. 6v5 EN / 6v4 EN) counts as a powerplay!
    
    shooting_en_pp = shooting_empty_net & (skater_diff >= 2)
    defending_en_or_goalie_pp = (~shooting_empty_net) & (skater_diff >= 0) & (defending_empty_net | (skater_diff > 0)) & (~is_6v5)

    is_pp = shooting_en_pp | defending_en_or_goalie_pp
    out["is_powerplay"] = is_pp.astype(int)

    state_str = shooting_skaters.astype(str) + "v" + defending_skaters.astype(str)
    out["pp_state"] = np.where(
        is_pp,
        np.where(any_empty_net, state_str + "_EN", state_str),
        "Non-PP"
    )

    goal_col = (
        pd.to_numeric(out["goal"], errors="coerce").fillna(0).eq(1)
        if "goal" in out.columns
        else pd.Series(False, index=out.index)
    )
    out["is_powerplay_goal"] = (is_pp & goal_col).astype(int)

    return out

def compute_pp_team_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Computes team-level power-play metrics using strict penalty-backed man advantages.

    - All-situations: `pp_shots_for`, `pp_goals_for`
    - Non-EN process: `pp_non_en_goals_for`, `pp_xGF`, `pp_off_gae_non_en` (is_empty_net == 0)
    - Short-handed goals against (`pp_shg_against`): goals scored by the PK team against the PP team
    """
    df = track_powerplay_goals(df)
    is_home = df["isHomeTeam"] == 1
    df["shooting_team"] = np.where(is_home, df["homeTeamCode"], df["awayTeamCode"])
    df["defending_team"] = np.where(is_home, df["awayTeamCode"], df["homeTeamCode"])

    # All teams list
    all_teams = sorted(list(set(df["homeTeamCode"].dropna().unique().tolist()) | set(df["awayTeamCode"].dropna().unique().tolist())))
    teams_df = pd.DataFrame({"team": all_teams})

    # Shots where shooting team is on PP
    pp_shots = df[df["is_powerplay"] == 1].copy()

    # 1. All-situations PP totals (Powerplay Goals For)
    pp_for = (
        pp_shots.groupby("shooting_team", as_index=False)
        .agg(
            pp_shots_for=("goal", "count"),
            pp_goals_for=("goal", "sum"),
        )
        .rename(columns={"shooting_team": "team"})
    )

    # 2. Non-EN PP xG and process metrics (is_empty_net == 0)
    if "is_empty_net" not in pp_shots.columns:
        pp_shots["is_empty_net"] = 0
    pp_non_en = pp_shots[pp_shots["is_empty_net"] == 0]
    pp_xg = (
        pp_non_en.groupby("shooting_team", as_index=False)
        .agg(
            pp_non_en_goals_for=("goal", "sum"),
            pp_xGF=("xg", "sum"),
        )
        .rename(columns={"shooting_team": "team"})
    )

    # 3. Short-handed goals against (`pp_shg_against`):
    # Conceded when defending team is on a powerplay, but the short-handed shooting team scores (goal == 1)
    # while maintaining goalie in net (is_empty_net == 0) and valid skater counts (shooting_skaters >= 3, defending_skaters <= 5).
    shg_df = df[
        (df["shooting_skaters"] < df["defending_skaters"]) &
        (df["shooting_skaters"] >= 3) &
        (df["defending_skaters"] <= 5) &
        (df["is_empty_net"] == 0) &
        (df["goal"] == 1)
    ].copy()

    shg_against = (
        shg_df.groupby("defending_team", as_index=False)
        .agg(pp_shg_against=("goal", "sum"))
        .rename(columns={"defending_team": "team"})
    )

    pp_teams = (
        teams_df.merge(pp_for, on="team", how="left")
        .merge(pp_xg, on="team", how="left")
        .merge(shg_against, on="team", how="left")
        .fillna(0)
    )

    int_cols = ["pp_shots_for", "pp_goals_for", "pp_non_en_goals_for", "pp_shg_against"]
    for col in int_cols:
        if col in pp_teams.columns:
            pp_teams[col] = pp_teams[col].astype(int)

    pp_teams["pp_off_gae_non_en"] = pp_teams["pp_non_en_goals_for"] - pp_teams["pp_xGF"]
    pp_teams["pp_net_goals"] = pp_teams["pp_goals_for"] - pp_teams["pp_shg_against"]

    pp_teams = pp_teams.sort_values(by=["pp_goals_for", "pp_xGF"], ascending=False).reset_index(drop=True)
    pp_teams.insert(0, "pp_rank", pp_teams.index + 1)
    return pp_teams

def main() -> None:
    test_df = pd.read_parquet(TEST_PREDICTIONS_PATH)

    season = int(test_df["season"].iloc[0])
    rankings = compute_team_metrics(test_df)
    pp_rankings = compute_pp_team_metrics(test_df)

    TEAM_RANKINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(TEAM_RANKINGS_PATH, index=False, encoding="utf-8-sig")
    pp_rankings.to_csv(PP_TEAM_RANKINGS_PATH, index=False, encoding="utf-8-sig")

    display_cols = [
        "rank",
        "team",
        "goals_for",
        "goals_against",
        "net_goals",
        "xGF",
        "xGA",
        "net_xg",
        "xgf_pct",
        "off_gae_non_en",
        "def_gsax_non_en",
    ]
    print(f"\n=== {season} Team Rankings (All-Sit Goals | Non-EN xG) ===")
    print(
        rankings[display_cols]
        .to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )
    print(f"\nSaved {len(rankings)} teams to {TEAM_RANKINGS_PATH}")
    print(f"Saved {len(pp_rankings)} teams to {PP_TEAM_RANKINGS_PATH}")


if __name__ == "__main__":
    main()