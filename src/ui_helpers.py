import pandas as pd
import streamlit as st
from src.config import PLAYER_RANKINGS_PATH, TEST_PREDICTIONS_PATH, TEAM_RANKINGS_PATH, GOALIE_RANKINGS_PATH

DEFAULT_HEADSHOT = "https://assets.nhle.com/mugs/nhl/default-skater.png"
DEFAULT_GOALIE_HEADSHOT = "https://assets.nhle.com/mugs/nhl/default-goalie.png"
DEFAULT_TEAM_LOGO = "https://assets.nhle.com/logos/nhl/svg/NHL_light.svg"

DIVISIONS: dict[str, list[str]] = {
    "Atlantic Division": ["BOS", "BUF", "DET", "FLA", "MTL", "OTT", "TBL", "TOR"],
    "Metropolitan Division": ["CAR", "CBJ", "NJD", "NYI", "NYR", "PHI", "PIT", "WSH"],
    "Central Division": ["CHI", "COL", "DAL", "MIN", "NSH", "STL", "UTA", "WPG"],
    "Pacific Division": ["ANA", "CGY", "EDM", "LAK", "SEA", "SJS", "VAN", "VGK"],
}

CONFERENCES: dict[str, list[str]] = {
    "Eastern Conference": DIVISIONS["Atlantic Division"] + DIVISIONS["Metropolitan Division"],
    "Western Conference": DIVISIONS["Central Division"] + DIVISIONS["Pacific Division"],
}

PRESET_TO_TEAMS: dict[str, list[str]] = {
    "Eastern Conference": CONFERENCES["Eastern Conference"],
    "Western Conference": CONFERENCES["Western Conference"],
    "Atlantic Division": DIVISIONS["Atlantic Division"],
    "Metropolitan Division": DIVISIONS["Metropolitan Division"],
    "Central Division": DIVISIONS["Central Division"],
    "Pacific Division": DIVISIONS["Pacific Division"],
}

PRESET_OPTIONS: list[str] = list(PRESET_TO_TEAMS.keys())


def render_team_filter(
    label: str,
    available_teams: list[str],
    team_key: str,
) -> list[str]:
    """Single multiselect with Conference/Division presets at the top before team codes."""
    avail_set = set(available_teams)
    current = st.session_state.get(team_key, [])

    expanded: list[str] = []
    changed = False
    for item in current:
        if item in PRESET_TO_TEAMS:
            changed = True
            for team_code in PRESET_TO_TEAMS[item]:
                if team_code in avail_set and team_code not in expanded:
                    expanded.append(team_code)
        elif item in avail_set and item not in expanded:
            expanded.append(item)
        else:
            changed = True

    if changed:
        st.session_state[team_key] = expanded

    options = PRESET_OPTIONS + available_teams
    selected = st.multiselect(
        label,
        options,
        placeholder="All teams",
        key=team_key,
    )
    return [t for t in selected if t in avail_set]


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
    team_rankings = pd.read_csv(TEAM_RANKINGS_PATH)
    return team_rankings


@st.cache_data
def load_pp_team_data():
    """Load power play team rankings."""
    from src.config import PP_TEAM_RANKINGS_PATH
    pp_rankings = pd.read_csv(PP_TEAM_RANKINGS_PATH)
    return pp_rankings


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


def render_kpi_with_headshot(col, label: str, row, value_text: str, size: int = 130) -> None:
    url = row.get("headshot") if hasattr(row, "get") else row["headshot"]
    if not isinstance(url, str) or not url.strip():
        url = DEFAULT_HEADSHOT
    name = row["shooterName"]
    with col:
        st.caption(label)
        st.markdown(f"<div class='kpi-name'>{name} ({value_text})</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='kpi-mug'><img src='{url}' width='{size}' height='{size}' "
            f"onerror=\"this.onerror=null;this.src='{DEFAULT_HEADSHOT}';\"></div>",
            unsafe_allow_html=True,
        )


def _safe_goalie_headshot(row) -> str:
    url = row.get("headshot") if hasattr(row, "get") else row["headshot"]
    if isinstance(url, str) and url.strip():
        return url.strip()
    return DEFAULT_GOALIE_HEADSHOT


def render_goalie_kpi_with_headshot(col, label: str, row, value_text: str, size: int = 130) -> None:
    url = _safe_goalie_headshot(row)
    name = row["goalieName"]
    with col:
        st.caption(label)
        st.markdown(f"<div class='kpi-name'>{name} ({value_text})</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='kpi-mug'><img src='{url}' width='{size}' height='{size}' "
            f"onerror=\"this.onerror=null;this.src='{DEFAULT_GOALIE_HEADSHOT}';\"></div>",
            unsafe_allow_html=True,
        )


def _team_logo_url(team_code: str) -> str:
    code = str(team_code).strip().upper()
    if not code or "/" in code:
        return DEFAULT_TEAM_LOGO
    return f"https://assets.nhle.com/logos/nhl/svg/{code}_dark.svg"


def render_team_kpi_with_logo(col, label: str, row, value_text: str, size: int = 130) -> None:
    team_code = row["team"]
    logo_url = _team_logo_url(team_code)
    with col:
        st.caption(label)
        st.markdown(f"<div class='kpi-name'>{team_code} ({value_text})</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='kpi-mug'><img src='{logo_url}' width='{size}' height='{size}' "
            f"onerror=\"this.onerror=null;this.src='{DEFAULT_TEAM_LOGO}';\"></div>",
            unsafe_allow_html=True,
        )


def render_player_header(player_row) -> None:
    headshot_url = player_row.get("headshot")
    if not isinstance(headshot_url, str) or not headshot_url.strip():
        headshot_url = DEFAULT_HEADSHOT

    with st.container(border=True):
        st.markdown(
            f"#### {player_row['shooterName']} ({player_row['team']} · {player_row['position']})"
        )
        try:
            st.image(headshot_url, width=110)
        except Exception:
            st.image(DEFAULT_HEADSHOT, width=110)
        st.caption(
            f"{int(player_row['shots'])} Shots · {int(player_row['actual_goals'])} Goals · "
            f"{player_row['expected_goals']:.2f} xG · {player_row['gae']:+.2f} GAE"
        )

