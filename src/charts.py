import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from matplotlib.colors import LinearSegmentedColormap
from sportypy.surfaces.hockey import NHLRink


def make_white_to_red_cmap(name: str = "white_to_red") -> LinearSegmentedColormap:
    """Create custom white-to-red colormap for xG density/contours."""
    colors = [
        "#ffffff",  # 0.0 xG (white)
        "#fee2e2",  # very soft pink
        "#fca5a5",  # light red
        "#ef4444",  # medium-bright red
        "#b91c1c",  # deep red
    ]
    return LinearSegmentedColormap.from_list(name, colors, N=256)


def create_quadrant_chart(filtered_df: pd.DataFrame) -> px.scatter:
    """Build Plotly scatter plot for elite goal scorer quadrants."""
    top_50 = filtered_df.nlargest(50, "actual_goals")
    if top_50.empty:
        return None

    x_mid = float(top_50["expected_goals"].median())
    y_mid = float(top_50["actual_goals"].median())

    x_max = float(top_50["expected_goals"].max()) * 1.12
    y_max = float(top_50["actual_goals"].max()) * 1.12
    diag_max = max(x_max, y_max)

    fig = px.scatter(
        top_50,
        x="expected_goals",
        y="actual_goals",
        color="gae",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        hover_name="shooterName",
        hover_data={
            "team": True,
            "position": True,
            "shots": True,
            "expected_goals": ":.2f",
            "actual_goals": True,
            "gae": ":+.2f",
            "gae_per_100_shots": ":+.2f",
            "goals_to_xg_ratio": ":.2f",
        },
        labels={
            "expected_goals": "Expected Goals (xG)",
            "actual_goals": "Actual Goals",
            "gae": "GAE",
            "shots": "Shots",
        },
        title="Top 50 Goal Scorers: Expected Goals vs. Actual Goals",
    )

    fig.add_vrect(x0=0, x1=x_mid, fillcolor="rgba(148, 163, 184, 0.04)", line_width=0, layer="below")
    fig.add_vrect(x0=x_mid, x1=x_max, fillcolor="rgba(56, 189, 248, 0.05)", line_width=0, layer="below")
    fig.add_hrect(y0=y_mid, y1=y_max, fillcolor="rgba(34, 197, 94, 0.05)", line_width=0, layer="below")
    fig.add_hrect(y0=0, y1=y_mid, fillcolor="rgba(239, 68, 68, 0.04)", line_width=0, layer="below")

    fig.add_vline(x=x_mid, line_dash="dot", line_color="rgba(255,255,255,0.45)", line_width=1.5)
    fig.add_hline(y=y_mid, line_dash="dot", line_color="rgba(255,255,255,0.45)", line_width=1.5)
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=diag_max,
        y1=diag_max,
        line=dict(color="rgba(200,200,200,0.45)", dash="dash", width=1.2),
    )

    annotations = [
        dict(x=x_max * 0.98, y=y_max * 0.96, text="<b>Proven Scorers</b><br>High xG · High Goals", showarrow=False, xanchor="right", yanchor="top", font=dict(size=12, color="#86efac")),
        dict(x=x_max * 0.02, y=y_max * 0.96, text="<b>Hot Finishers</b><br>Lower xG · High Goals", showarrow=False, xanchor="left", yanchor="top", font=dict(size=12, color="#93c5fd")),
        dict(x=x_max * 0.98, y=y_max * 0.03, text="<b>Snakebitten / Cold</b><br>High xG · Lower Goals", showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=12, color="#fca5a5")),
        dict(x=x_max * 0.02, y=y_max * 0.03, text="<b>Depth / Low-Event</b><br>Lower xG · Lower Goals", showarrow=False, xanchor="left", yanchor="bottom", font=dict(size=12, color="#cbd5e1")),
    ]
    fig.update_layout(
        annotations=annotations,
        xaxis=dict(range=[0, x_max]),
        yaxis=dict(range=[0, y_max]),
        height=520,
    )
    return fig


def create_shot_map_fig(player_shots: pd.DataFrame, vmax: float = 0.40) -> plt.Figure:
    """Generate Matplotlib/sportypy offensive zone shot map figure."""
    rink = NHLRink(
        rink_updates={
            "bench_length": 0.0,
            "bench_depth": 0.0,
            "penalty_box_length": 0.0,
            "penalty_box_depth": 0.0,
        }
    )

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    rink.draw(ax=ax, display_range="offense")
    ax.set_facecolor("#ffffff")
    fig.patch.set_facecolor("#ffffff")

    if len(player_shots) >= 12:
        x = player_shots["x_norm"].to_numpy()
        y = player_shots["y_norm"].to_numpy()
        values = np.clip(player_shots["xg"].to_numpy(), 0.0, None)

        contour = ax.tricontourf(
            x,
            y,
            values,
            levels=30,
            cmap=make_white_to_red_cmap(),
            vmin=0.0,
            vmax=vmax,
            alpha=0.85,
            zorder=5,
        )
        fig.colorbar(contour, ax=ax, shrink=0.75, label="Shot xG")
    else:
        ax.text(
            60.0,
            0.0,
            f"Not enough non-empty-net shots on net for a smooth contour ({len(player_shots)})",
            ha="center",
            va="center",
            fontsize=8.5,
            color="#334155",
            zorder=10,
        )

    ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.92, top=0.98, bottom=0.02)
    return fig
