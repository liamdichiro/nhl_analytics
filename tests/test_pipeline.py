import numpy as np
import pandas as pd
import pytest

from src.config import RAW_COLUMNS
from src.features import engineer_features
from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def test_no_leakage_columns():
    # MoneyPuck pre-computed probabilities must NEVER appear in RAW_COLUMNS or model features
    moneypuck_predictions = {
        "xGoal",
        "xFroze",
        "xRebound",
        "xPlayContinuedInZone",
        "xPlayContinuedOutsideZone",
        "xPlayStopped",
        "xShotWasOnGoal",
    }
    # Target and player identifiers may exist in RAW_COLUMNS for evaluation,
    # but must NEVER enter the ML feature matrix
    target_and_ids = {"goal", "shooterPlayerId", "shooterName"}

    model_features = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    assert moneypuck_predictions.isdisjoint(set(RAW_COLUMNS))
    assert (moneypuck_predictions | target_and_ids).isdisjoint(model_features)

def test_spatial_geometry_and_slot_flag():
    sample = pd.DataFrame(
        {
            "x_norm": [74.0, 85.0, 91.0],
            "y_norm": [0.0, 14.5, 2.0],
            "last_x_norm": [60.0, 85.0, 88.0],
            "last_y_norm": [0.0, 10.0, 2.0],
            "isHomeTeam": [1, 1, 0],
            "homeSkatersOnIce": [5, 5, 5],
            "awaySkatersOnIce": [5, 4, 5],
            "homeEmptyNet": [0, 0, 1],
            "awayEmptyNet": [0, 0, 0],
            "homeTeamGoals": [2, 1, 1],
            "awayTeamGoals": [2, 3, 3],
            "timeSinceLastEvent": [2.0, 0.0, 5.0],
            "timeSinceFaceoff": [15.0, 20.0, 40.0],
            "offWing": [0, 1, 0],
            "shotRebound": [0, 1, 0],
            "shotRush": [0, 0, 0],
            "shotType": ["WRIST", "SNAP", "WRAP"],
            "lastEventCategory": ["TAKE", "SHOT", "FAC"],
        }
    )

    out = engineer_features(sample)

    # Shot 0: 15 ft straight out in the slot -> distance 15.0, angle 0.0, is_slot 1
    assert np.isclose(out.loc[0, "shot_distance"], 15.0)
    assert np.isclose(out.loc[0, "shot_angle"], 0.0)
    assert out.loc[0, "is_slot"] == 1

    # Shot 2: behind the goal line (x_norm = 91 > 89) and away team shooting at empty net
    assert out.loc[2, "is_behind_goal_line"] == 1
    assert out.loc[2, "is_empty_net"] == 1
    assert out.loc[2, "score_diff"] == 2  # Away 3 - Home 1


def test_zero_time_since_last_event_no_inf():
    sample = pd.DataFrame(
        {
            "x_norm": [80.0],
            "y_norm": [5.0],
            "last_x_norm": [70.0],
            "last_y_norm": [-5.0],
            "isHomeTeam": [1],
            "homeSkatersOnIce": [5],
            "awaySkatersOnIce": [5],
            "homeEmptyNet": [0],
            "awayEmptyNet": [0],
            "homeTeamGoals": [0],
            "awayTeamGoals": [0],
            "timeSinceLastEvent": [0.0],
            "timeSinceFaceoff": [10.0],
            "offWing": [0],
            "shotRebound": [1],
            "shotRush": [0],
            "shotType": ["TIP"],
            "lastEventCategory": ["SHOT"],
        }
    )

    out = engineer_features(sample)
    assert np.isfinite(out["implied_puck_speed"]).all()


def test_powerplay_tracking_strict_rule():
    from src.evaluate_team import track_powerplay_goals

    sample = pd.DataFrame(
        {
            "isHomeTeam": [1, 1, 1, 0],
            # Shot 3: away team 5v4 with home penalty (homePenalty1TimeLeft = 30) -> away powerplay goal
            "homeSkatersOnIce": [5, 6, 5, 4],
            "awaySkatersOnIce": [4, 5, 5, 5],
            "homeEmptyNet": [0, 1, 0, 0],
            "awayEmptyNet": [0, 0, 0, 0],
            "homePenalty1TimeLeft": [0, 0, 60, 30],
            "awayPenalty1TimeLeft": [120, 0, 0, 0],
            "goal": [1, 1, 1, 1],
        }
    )

    out = track_powerplay_goals(sample)

    # Shot 0: home 5v4 with away penalty (120s left) -> True powerplay goal
    assert out.loc[0, "is_powerplay"] == 1
    assert out.loc[0, "is_powerplay_goal"] == 1

    # Shot 1: home 6v5 with empty net (awayEmptyNet=1) but NO penalty (awayPenalty1TimeLeft=0) -> NOT a powerplay goal
    assert out.loc[1, "is_powerplay"] == 0
    assert out.loc[1, "is_powerplay_goal"] == 0

    # Shot 2: home 5v5 even strength with penalty -> NOT a powerplay goal (no man advantage)
    assert out.loc[2, "is_powerplay"] == 0
    assert out.loc[2, "is_powerplay_goal"] == 0

    # Shot 3: away team 5v4 with home penalty (homePenalty1TimeLeft = 30) -> away powerplay goal
    assert out.loc[3, "is_powerplay"] == 1
    assert out.loc[3, "is_powerplay_goal"] == 1


def test_missing_penalty_clocks_and_zero_shot_teams():
    from src.evaluate_team import compute_pp_team_metrics

    # Dataframe missing penalty clock columns entirely or with NaN values, plus a team with zero powerplay shots
    sample = pd.DataFrame(
        {
            "season": [2026, 2026],
            "game_id": [20001, 20001],
            "isHomeTeam": [1, 1],
            "homeTeamCode": ["BOS", "BOS"],
            "awayTeamCode": ["MTL", "TOR"],
            "homeSkatersOnIce": [5, 5],
            "awaySkatersOnIce": [4, 5],
            "homeEmptyNet": [0, 0],
            "awayEmptyNet": [0, 0],
            "goal": [1, 0],
            "xg": [0.25, 0.10],
            "is_empty_net": [0, 0],
        }
    )

    pp_metrics = compute_pp_team_metrics(sample)

    # Ensure all mentioned teams (BOS, MTL, TOR) are present in rankings despite zero-shot/missing penalty columns
    assert "BOS" in pp_metrics["team"].values
    assert "MTL" in pp_metrics["team"].values
    assert "TOR" in pp_metrics["team"].values
    
    # TOR had 5v5 (no man advantage), so pp_shots_for should be 0
    tor_row = pp_metrics[pp_metrics["team"] == "TOR"].iloc[0]
    assert tor_row["pp_shots_for"] == 0