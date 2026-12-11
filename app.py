import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.config import GAE_RANKINGS_PATH, TEST_PREDICTIONS_PATH

st.set_page_config(page_title="NHL xG & GAE Analytics", layout="wide")


@st.cache_data
def load_data():
    rankings = pd.read_csv(GAE_RANKINGS_PATH)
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


rankings, shots = load_data()

st.title("NHL Expected Goals (xG) & Goals Above Expected (GAE)")
st.caption("Out-of-sample 2026 predictions powered by HistGradientBoosting trained on 2021–2025 NHL shot logs.")

# --- Sidebar Filters ---
st.sidebar.header("Filters")
min_shots = st.sidebar.slider("Minimum Unblocked Shots", min_value=10, max_value=150, value=50, step=5)
teams = sorted(rankings["latest_team"].dropna().unique().tolist())
selected_teams = st.sidebar.multiselect("Team", teams, default=[])
positions = sorted(rankings["position"].dropna().unique().tolist())
selected_pos = st.sidebar.multiselect("Position", positions, default=positions)

filtered = rankings[
    (rankings["unblocked_shots"] >= min_shots)
    & (rankings["position"].isin(selected_pos))
].copy()
if selected_teams:
    filtered = filtered[filtered["latest_team"].isin(selected_teams)]

# --- KPI Row ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Qualified Skaters", f"{len(filtered):,}")
c2.metric("2026 Holdout Shots", f"{len(shots):,}")
c3.metric("Actual vs. Expected Goals", f"{int(shots['goal'].sum()):,} / {shots['xg'].sum():.1f}")
top_player = filtered.iloc[0] if not filtered.empty else None
c4.metric(
    "Top GAE Leader",
    f"{top_player['shooterName']} ({top_player['gae']:+.2f})" if top_player is not None else "N/A",
)

tab1, tab2 = st.tabs(["Leaderboard & Finishing Quadrant", "2D Rink Shot Map"])

# --- Tab 1: Quadrant & Table ---
with tab1:
    if not filtered.empty:
        max_val = max(filtered["expected_goals"].max(), filtered["actual_goals"].max()) * 1.08
        fig_quad = px.scatter(
            filtered,
            x="expected_goals",
            y="actual_goals",
            color="gae",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            hover_name="shooterName",
            hover_data={
                "team": True,
                "position": True,
                "unblocked_shots": True,
                "gae": ":.2f",
                "gae_per_100_shots": ":.2f",
                "goals_to_xg_ratio": ":.2f",
            },
            labels={"expected_goals": "Expected Goals (xG)", "actual_goals": "Actual Goals", "gae": "GAE"},
            title="Expected Goals vs. Actual Goals (Above Dashed Line = Outperforming Shot Quality)",
        )
        fig_quad.add_shape(
            type="line", x0=0, y0=0, x1=max_val, y1=max_val,
            line=dict(color="gray", dash="dash"),
        )
        fig_quad.update_layout(height=460)
        st.plotly_chart(fig_quad, use_container_width=True)

    st.subheader("Player GAE Rankings")
    display_cols = [
        "rank", "headshot", "shooterName", "team", "position",
        "unblocked_shots", "actual_goals", "expected_goals",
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

# --- Tab 2: 2D Offensive-Zone Shot Map ---
with tab2:
    player_list = filtered["shooterName"].tolist() if not filtered.empty else rankings["shooterName"].tolist()
    chosen_player = st.selectbox("Select Skater", player_list)
    player_row = rankings[rankings["shooterName"] == chosen_player].iloc[0]
    player_shots = shots[shots["shooterPlayerId"] == player_row["shooterPlayerId"]].copy()
    player_shots["Outcome"] = player_shots["goal"].map({1: "Goal", 0: "Saved / Missed"})

    p_col1, p_col2 = st.columns([1, 5])
    with p_col1:
        st.image(player_row["headshot"], width=110)
    with p_col2:
        st.subheader(f"{player_row['shooterName']} ({player_row['team']} · {player_row['position']})")
        st.write(
            f"**{int(player_row['unblocked_shots'])}** Unblocked Shots  |  "
            f"**{int(player_row['actual_goals'])}** Goals  |  "
            f"**{player_row['expected_goals']:.2f}** xG  |  "
            f"**{player_row['gae']:+.2f}** GAE"
        )

    fig_rink = px.scatter(
        player_shots,
        x="x_norm",
        y="y_norm",
        color="xg",
        symbol="Outcome",
        symbol_map={"Goal": "star", "Saved / Missed": "circle"},
        color_continuous_scale="YlOrRd",
        range_x=[25, 95],
        range_y=[-42.5, 42.5],
        hover_data=["shotType", "shot_distance", "shot_angle", "xg"],
        labels={"x_norm": "Rink Length (ft)", "y_norm": "Rink Width (ft)", "xg": "Predicted xG"},
        title=f"Offensive-Zone Shot Locations — {chosen_player}",
    )
    # Draw goal line, crease, and net at +89 ft
    fig_rink.add_vline(x=89, line_color="red", line_width=2)
    fig_rink.add_shape(type="rect", x0=89, y0=-3, x1=92, y1=3, line=dict(color="red", width=2))
    fig_rink.add_shape(type="circle", x0=83, y0=-6, x1=95, y1=6, line=dict(color="dodgerblue", width=1.5), fillcolor="rgba(30,144,255,0.15)")
    fig_rink.update_traces(marker=dict(size=10, line=dict(width=0.5, color="black")))
    fig_rink.update_layout(height=540)
    st.plotly_chart(fig_rink, use_container_width=True)