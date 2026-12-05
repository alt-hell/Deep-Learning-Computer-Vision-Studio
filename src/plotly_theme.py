import plotly.graph_objects as go

PALETTE = {
    "red": "#EF4444",
    "crimson": "#DC2626",
    "deep_red": "#991B1B",
    "ember": "#D97757",
    "bronze": "#C2886D",
    "ivory": "#F5EFEA",
    "taupe": "#A8958D",
    "espresso": "#1C1311",
    "grid": "rgba(181, 163, 155, 0.10)",
    "bg": "rgba(0, 0, 0, 0)",
    "card": "rgba(22, 16, 14, 0.72)",
}

HEATMAP_CRIMSON = [
    [0.0, "#0D0909"],
    [0.35, "#3B1212"],
    [0.7, "#991B1B"],
    [1.0, "#EF4444"],
]


def apply_atelier_theme(fig: go.Figure, title: str = "", height: int = 370) -> go.Figure:
    """Apply clean obsidian-black, dark-espresso, and crimson Plotly styling."""
    fig.update_layout(
        title={
            "text": title,
            "font": {"family": "Space Grotesk, Inter, sans-serif", "size": 15, "color": "#F5EFEA"},
            "x": 0.01,
            "xanchor": "left",
        }
        if title
        else None,
        height=height,
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor="rgba(16, 11, 10, 0.65)",
        font={"family": "Plus Jakarta Sans, Inter, sans-serif", "color": "#D6C8C2", "size": 12},
        margin=dict(l=48, r=24, t=54 if title else 24, b=44),
        legend=dict(
            bgcolor="rgba(22, 16, 14, 0.85)",
            bordercolor="rgba(220, 38, 38, 0.22)",
            borderwidth=1,
            font={"size": 11.5, "color": "#F5EFEA"},
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        hoverlabel=dict(
            bgcolor="#16100E",
            bordercolor="#DC2626",
            font_size=12,
            font_family="JetBrains Mono, monospace",
            font_color="#F5EFEA",
        ),
    )
    fig.update_xaxes(
        gridcolor=PALETTE["grid"],
        zerolinecolor="rgba(181, 163, 155, 0.20)",
        tickfont={"color": "#A8958D", "size": 11},
        title_font={"color": "#D6C8C2", "size": 12},
        showline=True,
        linecolor="rgba(181, 163, 155, 0.14)",
    )
    fig.update_yaxes(
        gridcolor=PALETTE["grid"],
        zerolinecolor="rgba(181, 163, 155, 0.20)",
        tickfont={"color": "#A8958D", "size": 11},
        title_font={"color": "#D6C8C2", "size": 12},
        showline=True,
        linecolor="rgba(181, 163, 155, 0.14)",
    )
    return fig
