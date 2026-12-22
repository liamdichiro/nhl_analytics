import numpy as np
import pandas as pd
from src.config import CLEAN_SHOTS_PATH, FEATURES_PATH, GOAL_LINE_X


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Core spatial geometry relative to center of the net (89, 0)
    dx = GOAL_LINE_X - df["x_norm"]
    dy = df["y_norm"]

    df["shot_distance"] = np.sqrt(dx**2 + dy**2)
    df["shot_angle"] = np.degrees(np.arctan2(np.abs(dy), np.maximum(dx, 0.0)))
    df["is_behind_goal_line"] = (df["x_norm"] > GOAL_LINE_X).astype(int)
    df["is_slot"] = ((df["shot_distance"] <= 25.0) & (df["shot_angle"] <= 35.0)).astype(int)

    # 2. Shooter-perspective manpower & empty-net states
    is_home = df["isHomeTeam"] == 1
    df["shooting_skaters"] = np.where(is_home, df["homeSkatersOnIce"], df["awaySkatersOnIce"])
    df["defending_skaters"] = np.where(is_home, df["awaySkatersOnIce"], df["homeSkatersOnIce"])
    df["skater_diff"] = df["shooting_skaters"] - df["defending_skaters"]

    df["is_empty_net"] = np.where(is_home, df["awayEmptyNet"], df["homeEmptyNet"]).astype(int)

    # Penalty time left metadata for strict power-play verification
    home_pen = df["homePenalty1TimeLeft"] if "homePenalty1TimeLeft" in df.columns else 0.0
    away_pen = df["awayPenalty1TimeLeft"] if "awayPenalty1TimeLeft" in df.columns else 0.0
    df["shooting_pen_time"] = np.where(is_home, home_pen, away_pen)
    df["defending_pen_time"] = np.where(is_home, away_pen, home_pen)

    # 3. Score state from shooter's perspective
    shooting_goals = np.where(is_home, df["homeTeamGoals"], df["awayTeamGoals"])
    defending_goals = np.where(is_home, df["awayTeamGoals"], df["homeTeamGoals"])
    df["score_diff"] = shooting_goals - defending_goals

    # 4. Pre-shot puck movement & pace context
    prior_dx = df["x_norm"] - df["last_x_norm"]
    prior_dy = df["y_norm"] - df["last_y_norm"]
    df["prior_event_distance"] = np.sqrt(prior_dx**2 + prior_dy**2).fillna(0.0)

    safe_time = df["timeSinceLastEvent"].clip(lower=1.0).fillna(10.0)
    df["implied_puck_speed"] = df["prior_event_distance"] / safe_time
    df["time_since_last_event"] = df["timeSinceLastEvent"].fillna(10.0)
    df["time_since_faceoff"] = df["timeSinceFaceoff"].fillna(30.0)

    # 5. Clean binary & categorical flags
    for col in ["offWing", "shotRebound", "shotRush"]:
        df[col] = df[col].fillna(0).astype(int)

    df["shotType"] = df["shotType"].fillna("UNKNOWN").astype(str)
    df["lastEventCategory"] = df["lastEventCategory"].fillna("UNKNOWN").astype(str)

    return df


def main() -> None:
    print(f"Loading cleaned shots from {CLEAN_SHOTS_PATH}...")
    shots = pd.read_parquet(CLEAN_SHOTS_PATH)

    featured = engineer_features(shots)
    featured.to_parquet(FEATURES_PATH, index=False)

    print(f"Saved {len(featured):,} rows with {featured.shape[1]} total columns to {FEATURES_PATH}")
    print(f"Mean shot distance: {featured['shot_distance'].mean():.1f} ft | Mean angle: {featured['shot_angle'].mean():.1f}°")
    print(f"Slot shot goal rate: {featured.loc[featured['is_slot'] == 1, 'goal'].mean():.2%} vs. Non-slot: {featured.loc[featured['is_slot'] == 0, 'goal'].mean():.2%}")

if __name__ == "__main__":
    main()