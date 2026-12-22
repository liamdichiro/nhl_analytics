import matplotlib.pyplot as plt
import streamlit as st

from src.charts import create_quadrant_chart, create_shot_map_fig
from src.ui_helpers import (
    filter_goalie_rankings,
    filter_rankings,
    load_data,
    load_goalie_data,
    load_pp_team_data,
    load_team_data,
    prepare_player_shots,
    render_goalie_kpi_with_headshot,
    render_kpi_with_headshot,
    render_player_header,
    render_team_filter,
    render_team_kpi_with_logo,
)

st.set_page_config(page_title="NHL xG & GAE Analytics", layout="wide")

st.markdown(
    """
    <style>
        [data-testid="stSidebar"] .block-container { padding-top: 1.25rem; }
        .block-container { padding-top: 1.5rem; }
        .kpi-name { font-size: 1.55rem; font-weight: 600; line-height: 1.2; margin-bottom: 0.4rem; }
        .kpi-mug { display: flex; justify-content: center; margin: 0.35rem 0 1.75rem 0; }
        .kpi-mug img { width: 130px; height: 130px; object-fit: contain; }
        div[data-testid="stTabs"] { margin-top: 0.75rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

rankings, shots = load_data()
goalie_rankings, _ = load_goalie_data()
team_rankings = load_team_data()
pp_team_rankings = load_pp_team_data()

# --- Sidebar: Navigation + Conditional Filters ---
with st.sidebar:
    active_tab = st.radio(
        "Section",
        ["Skaters", "Goalies", "Teams"],
        label_visibility="collapsed",
    )
    st.divider()

    if active_tab == "Skaters":
        st.caption("SKATER FILTERS")
        min_shots = st.slider(
            "Minimum Shots", min_value=25, max_value=150, value=50, step=5, key="skater_min_shots"
        )
        teams = sorted(rankings["latest_team"].dropna().unique().tolist())
        selected_teams = render_team_filter("Team", teams, team_key="skater_teams")
        positions = sorted(rankings["position"].dropna().unique().tolist())
        selected_pos = st.multiselect("Position", positions, default=positions, key="skater_pos")
    elif active_tab == "Goalies":
        st.caption("GOALIE FILTERS")
        min_games = st.slider(
            "Minimum Games Played", min_value=1, max_value=84, value=8, step=1, key="goalie_min_games"
        )
        goalie_teams = sorted(goalie_rankings["latest_team"].dropna().unique().tolist())
        selected_goalie_teams = render_team_filter("Team", goalie_teams, team_key="goalie_teams")
    else:
        st.caption("TEAM FILTERS")
        team_list = sorted(team_rankings["team"].dropna().unique().tolist())
        selected_team_filter = render_team_filter("Select Team(s)", team_list, team_key="team_filter")

# --- Slim Header ---
h_left, h_right = st.columns([5, 2])
with h_left:
    st.markdown("### NHL Advanced Metrics")
with h_right:
    st.caption("2026 OOS · 2021–2025 train · Non-EN xG")

# =========================================================================
# SKATERS
# =========================================================================
if active_tab == "Skaters":
    filtered = filter_rankings(rankings, min_shots, selected_pos, selected_teams)

    c1, c2, c3, c4 = st.columns(4)
    if not filtered.empty:
        top_gae = filtered.nlargest(1, "gae").iloc[0]
        worst_gae = filtered.nsmallest(1, "gae").iloc[0]
        top_xg = filtered.nlargest(1, "expected_goals").iloc[0]
        worst_xg = filtered.nsmallest(1, "expected_goals").iloc[0]

        render_kpi_with_headshot(c1, "Top GAE Leader", top_gae, f"{top_gae['gae']:+.1f}")
        render_kpi_with_headshot(c2, "Worst GAE", worst_gae, f"{worst_gae['gae']:+.1f}")
        render_kpi_with_headshot(c3, "Top Expected Goals", top_xg, f"{top_xg['expected_goals']:.1f}")
        render_kpi_with_headshot(c4, "Worst Expected Goals", worst_xg, f"{worst_xg['expected_goals']:.1f}")
    else:
        for col, label in zip(
            (c1, c2, c3, c4),
            ("Top GAE Leader", "Worst GAE", "Top Expected Goals", "Worst Expected Goals"),
        ):
            col.metric(label, "N/A")

    sub_tab1, sub_tab2, sub_tab3 = st.tabs(
        ["Elite Goal Scorers Chart", "Leaderboard", "Player xG Shot Map"]
    )

    with sub_tab1:
        fig_quad = create_quadrant_chart(filtered)
        if fig_quad is not None:
            st.plotly_chart(fig_quad, use_container_width=True)

    with sub_tab2:
        st.caption("Player Leaderboard")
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

    with sub_tab3:
        player_list = (
            filtered["shooterName"].tolist()
            if not filtered.empty
            else rankings["shooterName"].tolist()
        )
        chosen_player = st.selectbox("Select Skater", player_list)
        player_row = rankings[rankings["shooterName"] == chosen_player].iloc[0]
        player_shots = prepare_player_shots(shots, player_row["shooterPlayerId"])

        card_col, _ = st.columns([2.2, 2.3])
        with card_col:
            render_player_header(player_row)

        col_rink, _ = st.columns([2.0, 2.5])
        with col_rink:
            fig = create_shot_map_fig(player_shots)
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)

# =========================================================================
# GOALIES
# =========================================================================
elif active_tab == "Goalies":
    filtered_goalies = filter_goalie_rankings(goalie_rankings, min_games, selected_goalie_teams)

    gc1, gc2, gc3, gc4 = st.columns(4)
    if not filtered_goalies.empty:
        top_g = filtered_goalies.nlargest(1, "GoalsSavedAbovex").iloc[0]
        worst_g = filtered_goalies.nsmallest(1, "GoalsSavedAbovex").iloc[0]
        top_xga = filtered_goalies.nlargest(1, "xGoalsAgainst").iloc[0]
        top_sv = filtered_goalies.nlargest(1, "sv_pct").iloc[0]

        render_goalie_kpi_with_headshot(gc1, "Top GSAx Leader", top_g, f"{top_g['GoalsSavedAbovex']:+.1f}")
        render_goalie_kpi_with_headshot(gc2, "Lowest GSAx", worst_g, f"{worst_g['GoalsSavedAbovex']:+.1f}")
        render_goalie_kpi_with_headshot(gc3, "Highest SV%", top_sv, f"{top_sv['sv_pct']:.1f}%")
        render_goalie_kpi_with_headshot(gc4, "Highest xGA", top_xga, f"{top_xga['xGoalsAgainst']:.1f}")
    else:
        for col, label in zip(
            (gc1, gc2, gc3, gc4),
            ("Top GSAx Leader", "Lowest GSAx", "Highest xGA", "Highest SV%"),
        ):
            col.metric(label, "N/A")

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    goalie_display_cols = [
        "rank", "headshot", "goalieName", "team",
        "games_played", "sog_faced", "goals_against",
        "xGoalsAgainst", "GoalsSavedAbovex", "sv_pct",
    ]
    st.dataframe(
        filtered_goalies[goalie_display_cols],
        column_config={
            "headshot": st.column_config.ImageColumn("Photo", width="small"),
            "xGoalsAgainst": st.column_config.NumberColumn("xGA", format="%.1f"),
            "GoalsSavedAbovex": st.column_config.NumberColumn("GSAx", format="%+.1f"),
            "sv_pct": st.column_config.NumberColumn("SV %", format="%.1f%%"),
        },
        use_container_width=True,
        hide_index=True,
    )

# =========================================================================
# TEAMS
# =========================================================================
else:
    team_sub_tab1, team_sub_tab2 = st.tabs(["Overall Team Metrics", "Power Play Metrics"])

    with team_sub_tab1:
        filtered_teams = team_rankings.copy()
        if selected_team_filter:
            filtered_teams = filtered_teams[filtered_teams["team"].isin(selected_team_filter)]

        tc1, tc2, tc3, tc4 = st.columns(4)
        if not filtered_teams.empty:
            top_net = filtered_teams.nlargest(1, "net_xg").iloc[0]
            worst_net = filtered_teams.nsmallest(1, "net_xg").iloc[0]
            top_off = filtered_teams.nlargest(1, "xGF").iloc[0]
            top_def = filtered_teams.nsmallest(1, "xGA").iloc[0]

            render_team_kpi_with_logo(tc1, "Best Net xG", top_net, f"{top_net['net_xg']:+.2f}")
            render_team_kpi_with_logo(tc2, "Lowest Net xG", worst_net, f"{worst_net['net_xg']:+.2f}")
            render_team_kpi_with_logo(tc3, "Highest xGF", top_off, f"{top_off['xGF']:.1f}")
            render_team_kpi_with_logo(tc4, "Lowest xGA", top_def, f"{top_def['xGA']:.1f}")
        else:
            for col, label in zip(
                (tc1, tc2, tc3, tc4),
                ("Best Net xG", "Lowest Net xG", "Highest xGF", "Lowest xGA"),
            ):
                col.metric(label, "N/A")

        st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

        st.caption(
            "Goals For/Against include empty nets; xGF, xGA, Net xG, and GAE/GSAx exclude shots on empty nets."
        )
        team_display_cols = [
            "rank", "team", "goals_for", "goals_against", "net_goals",
            "xGF", "xGA", "net_xg", "xgf_pct", "off_gae_non_en", "def_gsax_non_en",
        ]
        st.dataframe(
            filtered_teams[team_display_cols],
            column_config={
                "xGF": st.column_config.NumberColumn("xGF", format="%.2f"),
                "xGA": st.column_config.NumberColumn("xGA", format="%.2f"),
                "net_xg": st.column_config.NumberColumn("Net xG", format="%+.2f"),
                "xgf_pct": st.column_config.NumberColumn("xGF %", format="%.1f%%"),
                "off_gae_non_en": st.column_config.NumberColumn("Off. GAE", format="%+.2f"),
                "def_gsax_non_en": st.column_config.NumberColumn("Def. GSAx", format="%+.2f"),
            },
            use_container_width=True,
            hide_index=True,
        )

    with team_sub_tab2:
        filtered_pp_teams = pp_team_rankings.copy()
        if selected_team_filter:
            filtered_pp_teams = filtered_pp_teams[filtered_pp_teams["team"].isin(selected_team_filter)]

        ppc1, ppc2, ppc3, ppc4 = st.columns(4)
        if not filtered_pp_teams.empty:
            top_pp_goals = filtered_pp_teams.nlargest(1, "pp_goals_for").iloc[0]
            top_pp_xg = filtered_pp_teams.nlargest(1, "pp_xGF").iloc[0]
            top_pp_gae = filtered_pp_teams.nlargest(1, "pp_off_gae_non_en").iloc[0]
            top_shg_allowed = filtered_pp_teams.nlargest(1, "pp_shg_against").iloc[0]

            render_team_kpi_with_logo(ppc1, "Most PP Goals", top_pp_goals, f"{top_pp_goals['pp_goals_for']}")
            render_team_kpi_with_logo(ppc2, "Highest PP xGF", top_pp_xg, f"{top_pp_xg['pp_xGF']:.2f}")
            render_team_kpi_with_logo(ppc3, "Best PP Off. GAE", top_pp_gae, f"{top_pp_gae['pp_off_gae_non_en']:+.2f}")
            render_team_kpi_with_logo(ppc4, "Most SHG Allowed", top_shg_allowed, f"{top_shg_allowed['pp_shg_against']:d}")
        else:
            for col, label in zip(
                (ppc1, ppc2, ppc3, ppc4),
                ("Most PP Goals", "Highest PP xGF", "Best PP Off. GAE", "Best PP Net Goals"),
            ):
                col.metric(label, "N/A")

        st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

        st.caption(
            "Power Play metrics track situations with a strict man advantage and active penalty in effect (excluding pulled-goalie 6v5 situations without a penalty)."
        )
        pp_display_cols = [
            "pp_rank", "team", "pp_shots_for", "pp_goals_for",
            "pp_xGF", "pp_off_gae_non_en", "pp_shg_against", "pp_net_goals",
        ]
        st.dataframe(
            filtered_pp_teams[pp_display_cols],
            column_config={
                "pp_xGF": st.column_config.NumberColumn("PP xGF", format="%.2f"),
                "pp_off_gae_non_en": st.column_config.NumberColumn("PP Off. GAE", format="%+.2f"),
            },
            use_container_width=True,
            hide_index=True,
        )