import plotly.graph_objects as go

PALETTE = {
    "navy": "#13263E",
    "royal": "#1E3A5F",
    "cobalt": "#2B5B9E",
    "cerulean": "#4A7EC0",
    "sky": "#89ADD9",
    "mist": "#D6E3F2",
    "slate": "#5A718B",
    "oat": "#DED7C8",
    "cream": "#FAF7F2",
    "paper": "#FFFFFF",
    "grid": "rgba(30, 58, 95, 0.08)",
    "bg": "rgba(0, 0, 0, 0)",
}

HEATMAP_CLASSIC = [
    [0.0, "#F7F9FC"],
    [0.35, "#D6E3F2"],
    [0.7, "#3B71B8"],
    [1.0, "#13263E"],
]


def apply_atelier_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply classic editorial white-cream-and-blue Plotly styling."""
    fig.update_layout(
        title={
            "text": title,
            "font": {"family": "Libre Baskerville, Georgia, serif", "size": 15, "color": "#13263E"},
            "x": 0.01,
            "xanchor": "left",
        }
        if title
        else None,
        height=height,
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor="#FAF9F6",
        font={"family": "Inter, system-ui, sans-serif", "color": "#1E3A5F", "size": 12},
        margin=dict(l=52, r=28, t=58 if title else 28, b=48),
        legend=dict(
            bgcolor="rgba(255, 255, 255, 0.94)",
            bordercolor="rgba(30, 58, 95, 0.14)",
            borderwidth=1,
            font={"size": 11.5, "color": "#13263E"},
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        hoverlabel=dict(
            bgcolor="#13263E",
            bordercolor="#2B5B9E",
            font_size=12,
            font_family="JetBrains Mono, monospace",
            font_color="#FFFFFF",
        ),
    )
    fig.update_xaxes(
        gridcolor=PALETTE["grid"],
        zerolinecolor="rgba(30, 58, 95, 0.16)",
        tickfont={"color": "#5A718B", "size": 11},
        title_font={"color": "#1E3A5F", "size": 12},
        showline=True,
        linecolor="rgba(30, 58, 95, 0.18)",
    )
    fig.update_yaxes(
        gridcolor=PALETTE["grid"],
        zerolinecolor="rgba(30, 58, 95, 0.16)",
        tickfont={"color": "#5A718B", "size": 11},
        title_font={"color": "#1E3A5F", "size": 12},
        showline=True,
        linecolor="rgba(30, 58, 95, 0.18)",
    )
    return fig
