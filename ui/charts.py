"""Clean, cohesive editorial Plotly chart builders."""
from __future__ import annotations

import plotly.graph_objects as go

FONT_FAMILY = "Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, sans-serif"


def style_figure(fig: go.Figure, height: int = 330, show_legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color="#334155", size=12),
        showlegend=show_legend,
        margin=dict(l=8, r=28, t=16, b=8),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_family=FONT_FAMILY, bordercolor="#0F172A"),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#F1F5F9",
        zeroline=False,
        tickfont=dict(color="#64748B", size=11),
        title_font=dict(color="#64748B", size=11),
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        tickfont=dict(color="#1E293B", size=12),
        title_font=dict(color="#64748B", size=11),
    )
    return fig
