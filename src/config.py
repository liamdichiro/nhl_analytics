from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Output file paths
CLEAN_SHOTS_PATH = PROCESSED_DATA_DIR / "shots_clean.parquet"
FEATURES_PATH = PROCESSED_DATA_DIR / "features.parquet"
TEST_PREDICTIONS_PATH = PROCESSED_DATA_DIR / "test_predictions.parquet"
PLAYER_RANKINGS_PATH = RESULTS_DIR / "player_rankings.csv"
GOALIE_RANKINGS_PATH = RESULTS_DIR / "goalie_rankings.csv"
TEAM_RANKINGS_PATH = RESULTS_DIR / "team_rankings.csv"
PP_TEAM_RANKINGS_PATH = RESULTS_DIR / "pp_team_rankings.csv"

# NHL rink constants (in feet)
GOAL_LINE_X = 89.0

# Valid unblocked shot events
VALID_EVENTS = ["GOAL", "SHOT", "MISS"]

# Strict column allowlist (excludes MoneyPuck's pre-computed xGoal predictions to prevent leakage)
RAW_COLUMNS = [
    "shotID",
    "season",
    "game_id",
    "period",
    "time",
    "homeTeamCode",
    "awayTeamCode",
    "team",
    "isHomeTeam",
    "shooterPlayerId",
    "shooterName",
    "shooterLeftRight",
    "playerPositionThatDidEvent",
    "event",
    "goal",
    "shotType",
    "offWing",
    "xCordAdjusted",
    "yCordAdjusted",
    "shotRebound",
    "shotRush",
    "homeSkatersOnIce",
    "awaySkatersOnIce",
    "homeEmptyNet",
    "awayEmptyNet",
    "homeTeamGoals",
    "awayTeamGoals",
    "goalieIdForShot",
    "goalieNameForShot",
    "timeSinceLastEvent",
    "timeSinceFaceoff",
    "lastEventCategory",
    "lastEventxCord_adjusted",
    "lastEventyCord_adjusted",
    "homePenalty1TimeLeft",
    "awayPenalty1TimeLeft",
]