import pandas as pd
import streamlit as st
from src.config import PLAYER_RANKINGS_PATH, TEST_PREDICTIONS_PATH, TEAM_RANKINGS_PATH, GOALIE_RANKINGS_PATH


@st.cache_data
def load_data():
    """Load GAE rankings and test prediction shot log with generated headshot URLs."""
    rankings = pd.read_csv(PLAYER_RANKINGS_PATH)
    shots = pd.read_parquet(TEST_PREDICTIONS_PATH)

    # Build official NHL CDN headshot URLs from shooterPlayerId + latest team
    rankings["latest_team"] = rankings["team"].astype(str).str.split("/").str[-1]
    rankings["headshot"] = (
        "https://assets.nhle.com/mugs/nhl/20252026/"
        + rankings["latest_team"]
        + "/"
        + rankings["shooterPlayerId"].astype(str)
        + ".png"
    )
    return rankings, shots


@st.cache_data
def load_team_data():
    """Load team xG and GAE rankings."""
    from src.config import TEAM_RANKINGS_PATH
    team_rankings = pd.read_csv(TEAM_RANKINGS_PATH)
    return team_rankings


@st.cache_data
def load_goalie_data():
    """Load goalie GSAx rankings and test prediction shot log with generated headshot URLs."""
    goalie_rankings = pd.read_csv(GOALIE_RANKINGS_PATH)
    shots = pd.read_parquet(TEST_PREDICTIONS_PATH)

    goalie_rankings["latest_team"] = goalie_rankings["team"].astype(str).str.split("/").str[-1]
    goalie_rankings["headshot"] = (
        "https://assets.nhle.com/mugs/nhl/20252026/"
        + goalie_rankings["latest_team"]
        + "/"
        + goalie_rankings["goalieIdForShot"].astype(str)
        + ".png"
    )
    return goalie_rankings, shots


def filter_rankings(
    rankings: pd.DataFrame,
    min_shots: int,
    selected_pos: list[str],
    selected_teams: list[str],
) -> pd.DataFrame:
    """Filter rankings dataframe by minimum shots, position, and team selections."""
    filtered = rankings[
        (rankings["shots"] >= min_shots)
        & (rankings["position"].isin(selected_pos))
    ].copy()
    if selected_teams:
        filtered = filtered[filtered["latest_team"].isin(selected_teams)]
    return filtered


def filter_goalie_rankings(
    rankings: pd.DataFrame,
    min_games: int,
    selected_teams: list[str],
) -> pd.DataFrame:
    """Filter goalie rankings dataframe by minimum games played and team selections."""
    filtered = rankings[
        rankings["games_played"] >= min_games
    ].copy()
    if selected_teams:
        filtered = filtered[filtered["latest_team"].isin(selected_teams)]
    return filtered


def prepare_player_shots(shots: pd.DataFrame, player_id: int) -> pd.DataFrame:
    """Extract and clean player shot log (filtering out empty-net and non-shot events)."""
    player_shots = shots[
        shots["shooterPlayerId"].astype(int) == int(player_id)
    ].copy()

    if "is_empty_net" in player_shots.columns:
        player_shots = player_shots[player_shots["is_empty_net"] == 0]
    if "event" in player_shots.columns:
        player_shots = player_shots[player_shots["event"].isin(["SHOT", "GOAL"])]

    return player_shots.dropna(subset=["x_norm", "y_norm", "xg"])
