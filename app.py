import matplotlib.pyplot as plt
import streamlit as st

from src.charts import create_quadrant_chart, create_shot_map_fig
from src.ui_helpers import (
    filter_goalie_rankings,
    filter_rankings,
    load_data,
    load_goalie_data,
    load_team_data,
    prepare_player_shots,
)

st.set_page_config(page_title="NHL xG & GAE Analytics", layout="wide")

rankings, shots = load_data()
goalie_rankings, _ = load_goalie_data()
team_rankings = load_team_data()

st.title("NHL Expected Goals (xG) & Goals Above Expected (GAE)")
st.caption("Out-of-sample 2026 predictions trained on 2021–2025 NHL shot logs.")

# --- Top-Level Navigation Tabs ---
main_tab1, main_tab2, main_tab3 = st.tabs(["Skaters (GAE)", "Goalies (GSAx)", "Teams (xG / GAE)"])

# =========================================================================
# TAB 1: SKATERS
# =========================================================================
with main_tab1:
    st.sidebar.header("Skater Filters")
    min_shots = st.sidebar.slider("Minimum Shots", min_value=25, max_value=150, value=50, step=5)
    teams = sorted(rankings["latest_team"].dropna().unique().tolist())
    selected_teams = st.sidebar.multiselect("Team", teams, default=[], key="skater_teams")
    positions = sorted(rankings["position"].dropna().unique().tolist())
    selected_pos = st.sidebar.multiselect("Position", positions, default=positions)

    filtered = filter_rankings(rankings, min_shots, selected_pos, selected_teams)

    # --- Skater KPI Row ---
    c1, c2, c3, c4 = st.columns(4)
    if not filtered.empty:
        top_player_gae = filtered.nlargest(1, "gae").iloc[0]
        worst_player_gae = filtered.nsmallest(1, "gae").iloc[0]
        top_player_xg = filtered.nlargest(1, "expected_goals").iloc[0]
        worst_player_xg = filtered.nsmallest(1, "expected_goals").iloc[0]

        c1.metric("Top GAE Leader", f"{top_player_gae['shooterName']} ({top_player_gae['gae']:+.1f})")
        c2.metric("Worst GAE", f"{worst_player_gae['shooterName']} ({worst_player_gae['gae']:+.1f})")
        c3.metric("Top Expected Goals", f"{top_player_xg['shooterName']} ({top_player_xg['expected_goals']:.1f})")
        c4.metric("Worst Expected Goals", f"{worst_player_xg['shooterName']} ({worst_player_xg['expected_goals']:.1f})")
    else:
        c1.metric("Top GAE Leader", "N/A")
        c2.metric("Worst GAE", "N/A")
        c3.metric("Top Expected Goals", "N/A")
        c4.metric("Worst Expected Goals", "N/A")

    sub_tab1, sub_tab2 = st.tabs(["Leaderboard & Finishing Quadrant", "Player xG Shot Map"])

    with sub_tab1:
        fig_quad = create_quadrant_chart(filtered)
        if fig_quad is not None:
            st.plotly_chart(fig_quad, use_container_width=True)

        st.subheader("Player GAE Rankings")
        display_cols = [
            "rank", "headshot", "shooterName", "team", "position",
            "shots", "actual_goals", "expected_goals",
            "gae", "gae_per_100_shots", "goals_to_xg_ratio",
        ]
        st.dataframe(
            filtered[display_cols],
            column_config={
                "headshot": st.column_config.ImageColumn("Photo", width="small"),
                "expected_goals": st.column_config.NumberColumn("xG", format="%.2f"),
                "gae": st.column_config.NumberColumn("GAE", format="%+.2f"),
                "gae_per_100_shots": st.column_config.NumberColumn("GAE / 100", format="%+.2f"),
                "goals_to_xg_ratio": st.column_config.NumberColumn("Goals / xG", format="%.2f"),
            },
            use_container_width=True,
            hide_index=True,
        )

    with sub_tab2:
        player_list = (
            filtered["shooterName"].tolist()
            if not filtered.empty
            else rankings["shooterName"].tolist()
        )
        chosen_player = st.selectbox("Select Skater", player_list)
        player_row = rankings[rankings["shooterName"] == chosen_player].iloc[0]

        player_shots = prepare_player_shots(shots, player_row["shooterPlayerId"])

        p_col1, p_col2 = st.columns([1, 5])
        with p_col1:
            st.image(player_row["headshot"], width=110)
        with p_col2:
            st.subheader(f"{player_row['shooterName']} ({player_row['team']} · {player_row['position']})")
            st.write(
                f"**{int(player_row['shots'])}** Shots  |  "
                f"**{int(player_row['actual_goals'])}** Goals  |  "
                f"**{player_row['expected_goals']:.2f}** xG  |  "
                f"**{player_row['gae']:+.2f}** GAE"
            )

        col_rink, _ = st.columns([2.0, 2.5])
        with col_rink:
            fig = create_shot_map_fig(player_shots)
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)

# =========================================================================
# TAB 2: GOALIES
# =========================================================================
with main_tab2:
    st.sidebar.header("Goalie Filters")
    max_gp = int(goalie_rankings["games_played"].max()) if not goalie_rankings.empty else 1
    min_games = st.sidebar.slider("Minimum Games Played", min_value=1, max_value=84, value=8, step=1, key="goalie_min_games")
    goalie_teams = sorted(goalie_rankings["latest_team"].dropna().unique().tolist())
    selected_goalie_teams = st.sidebar.multiselect("Team", goalie_teams, default=[], key="goalie_teams")

    filtered_goalies = filter_goalie_rankings(goalie_rankings, min_games, selected_goalie_teams)

    # --- Goalie KPI Row ---
    gc1, gc2, gc3, gc4 = st.columns(4)
    if not filtered_goalies.empty:
        top_goalie = filtered_goalies.nlargest(1, "GoalsSavedAbovex").iloc[0]
        worst_goalie = filtered_goalies.nsmallest(1, "GoalsSavedAbovex").iloc[0]
        top_xga = filtered_goalies.nlargest(1, "xGoalsAgainst").iloc[0]
        top_sv = filtered_goalies.nlargest(1, "sv_pct").iloc[0]

        gc1.metric("Top GSAx Leader", f"{top_goalie['goalieName']} ({top_goalie['GoalsSavedAbovex']:+.1f})")
        gc2.metric("Lowest GSAx", f"{worst_goalie['goalieName']} ({worst_goalie['GoalsSavedAbovex']:+.1f})")
        gc3.metric("Highest xGA", f"{top_xga['goalieName']} ({top_xga['xGoalsAgainst']:.1f})")
        gc4.metric("Highest SV%", f"{top_sv['goalieName']} ({top_sv['sv_pct']:.2f}%)")
    else:
        gc1.metric("Top GSAx Leader", "N/A")
        gc2.metric("Lowest GSAx", "N/A")
        gc3.metric("Highest xGA", "N/A")
        gc4.metric("Highest SV%", "N/A")

    st.subheader("Goalie GSAx Rankings")
    goalie_display_cols = [
        "rank", "headshot", "goalieName", "team",
        "games_played", "sog_faced", "goals_against",
        "xGoalsAgainst", "GoalsSavedAbovex", "sv_pct",
    ]
    st.dataframe(
        filtered_goalies[goalie_display_cols],
        column_config={
            "headshot": st.column_config.ImageColumn("Photo", width="small"),
            "xGoalsAgainst": st.column_config.NumberColumn("xGA", format="%.2f"),
            "GoalsSavedAbovex": st.column_config.NumberColumn("GSAx", format="%+.2f"),
            "sv_pct": st.column_config.NumberColumn("SV %", format="%.2f%%"),
        },
        use_container_width=True,
        hide_index=True,
    )

# =========================================================================
# TAB 3: TEAMS
# =========================================================================
with main_tab3:
    st.sidebar.header("Team Filters")
    team_list = sorted(team_rankings["team"].dropna().unique().tolist())
    selected_team_filter = st.sidebar.multiselect("Select Team(s)", team_list, default=[], key="team_filter")

    filtered_teams = team_rankings.copy()
    if selected_team_filter:
        filtered_teams = filtered_teams[filtered_teams["team"].isin(selected_team_filter)]

    # --- Team KPI Row ---
    tc1, tc2, tc3, tc4 = st.columns(4)
    if not filtered_teams.empty:
        top_net_xg = filtered_teams.nlargest(1, "net_xg").iloc[0]
        worst_net_xg = filtered_teams.nsmallest(1, "net_xg").iloc[0]
        top_off = filtered_teams.nlargest(1, "xGF").iloc[0]
        top_def = filtered_teams.nsmallest(1, "xGA").iloc[0]

        tc1.metric("Best Net xG", f"{top_net_xg['team']} ({top_net_xg['net_xg']:+.2f})")
        tc2.metric("Lowest Net xG", f"{worst_net_xg['team']} ({worst_net_xg['net_xg']:+.2f})")
        tc3.metric("Highest xGF (Offense)", f"{top_off['team']} ({top_off['xGF']:.1f})")
        tc4.metric("Lowest xGA (Defense)", f"{top_def['team']} ({top_def['xGA']:.1f})")
    else:
        tc1.metric("Best Net xG", "N/A")
        tc2.metric("Lowest Net xG", "N/A")
        tc3.metric("Highest xGF", "N/A")
        tc4.metric("Lowest xGA", "N/A")

    st.subheader("Team Expected Goals & GAE Rankings")
    team_display_cols = [
        "rank", "team", "shots_for", "goals_for", "xGF", "off_gae",
        "shots_against", "goals_against", "xGA", "def_gsax", "net_xg",
    ]
    st.dataframe(
        filtered_teams[team_display_cols],
        column_config={
            "xGF": st.column_config.NumberColumn("xGF", format="%.2f"),
            "off_gae": st.column_config.NumberColumn("Off GAE", format="%+.2f"),
            "xGA": st.column_config.NumberColumn("xGA", format="%.2f"),
            "def_gsax": st.column_config.NumberColumn("Def GSAx", format="%+.2f"),
            "net_xg": st.column_config.NumberColumn("Net xG", format="%+.2f"),
        },
        use_container_width=True,
        hide_index=True,
    )