"""Tab 1: What's Happening? — Plain-English Executive Summary, Traffic-Light Scorecards & Fair Trend."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from core.analyzer import compute_simple_breakdown
from core.storytelling import build_whats_happening_story
from ui.styles import render_kpi_card


def render_happening_tab(
    filtered_df: pd.DataFrame,
    kpis: Dict[str, Any],
    own_brand: str,
    run_comp: Optional[Dict[str, Any]],
    fair_l4l: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Render Tab 1: plain-English summary, 4 KPI cards, Platform & Topic charts, and Fair Run Comparison."""
    if filtered_df.empty or not kpis:
        st.info("No AI answers match the current filters. Try widening the filters on the left.")
        return pd.DataFrame(), pd.DataFrame()

    # 1. Plain-English Executive Summary Box
    bullets = build_whats_happening_story(filtered_df, kpis, own_brand, run_comp=run_comp)
    with st.container(border=True):
        st.markdown(f"#### The Short Version ({own_brand})")
        for b in bullets:
            st.markdown(f"- {b}")

    st.write("")

    # 2. Four Clean Traffic-Light Scorecards (Simple, Client-Readable)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        p = kpis["presence"]
        render_kpi_card(
            "AI Visibility (Presence)",
            f"{p['value']}%",
            p["status"][0],
            p["status"][1],
            f"Answers mentioning {own_brand} • {p['target']}",
        )
    with c2:
        p1 = kpis["pos1"]
        render_kpi_card(
            "Named First (#1 Spot)",
            f"{p1['value']}%",
            p1["status"][0],
            p1["status"][1],
            f"When mentioned, named first • {p1['target']}",
        )
    with c3:
        sov = kpis["brand_sov"]
        render_kpi_card(
            "Share of Brand Voice",
            f"{sov['value']}%",
            sov["status"][0],
            sov["status"][1],
            f"Our share of all brand mentions • {sov['target']}",
        )
    with c4:
        cit = kpis["citation_sov"]
        render_kpi_card(
            "Brand Website Links",
            f"{cit['value']}%",
            cit["status"][0],
            cit["status"][1],
            f"AI links pointing to our site • {cit['target']}",
        )

    st.write("")

    # 3. Two Simple Horizontal Bar Charts: Where We Win vs. Lag (By AI Platform & By Topic)
    plat_df = compute_simple_breakdown(filtered_df, "AI Platform")
    topic_df = compute_simple_breakdown(filtered_df, "Topic")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### Visibility by AI Platform")
        fig_p = px.bar(
            plat_df,
            x="Visible (%)",
            y="AI Platform",
            orientation="h",
            text="Visible (%)",
            color="Visible (%)",
            color_continuous_scale=["#F97066", "#FDB022", "#32D583"],
            range_color=[20, 85],
        )
        fig_p.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
        fig_p.update_layout(
            height=320,
            xaxis=dict(range=[0, 108], title="% of Answers Mentioning Us"),
            yaxis=dict(title="", autorange="reversed"),
            coloraxis_showscale=False,
            margin=dict(l=10, r=20, t=10, b=10),
        )
        st.plotly_chart(fig_p, width="stretch")

    with col_r:
        st.markdown("#### Visibility by Parenting Topic")
        fig_t = px.bar(
            topic_df.head(12),
            x="Visible (%)",
            y="Topic",
            orientation="h",
            text="Visible (%)",
            color="Visible (%)",
            color_continuous_scale=["#F97066", "#FDB022", "#32D583"],
            range_color=[20, 85],
        )
        fig_t.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
        fig_t.update_layout(
            height=320,
            xaxis=dict(range=[0, 108], title="% of Answers Mentioning Us"),
            yaxis=dict(title="", autorange="reversed"),
            coloraxis_showscale=False,
            margin=dict(l=10, r=20, t=10, b=10),
        )
        st.plotly_chart(fig_t, width="stretch")

    with st.expander("See exact numbers by AI Platform & Topic"):
        t_a, t_b = st.columns(2)
        t_a.dataframe(plat_df, width="stretch", hide_index=True)
        t_b.dataframe(topic_df, width="stretch", hide_index=True)

    # 4. Fair Run-over-Run Comparison (when 2+ dates are present)
    if run_comp and run_comp["meta"]["l4l_rows"] > 0:
        st.divider()
        da, db = run_comp["date_a"], run_comp["date_b"]
        st.markdown(f"#### What Changed: {da} vs. {db}")
        if fair_l4l:
            st.caption(
                f"Fair Apples-to-Apples comparison on the exact same **{run_comp['meta']['common_prompts']:,} questions** "
                "asked in both runs (new or removed questions are automatically excluded so numbers stay honest)."
            )
        else:
            st.warning("Apples-to-Apples fairness is currently OFF in the sidebar — prompt list changes may affect deltas.")

        ma, mb = run_comp["metrics_a"], run_comp["metrics_b"]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("AI Visibility", f"{mb['pres']}%", f"{mb['pres'] - ma['pres']:+.1f} pts")
        d2.metric("Named First (#1)", f"{mb['pos1']}%", f"{mb['pos1'] - ma['pos1']:+.1f} pts")
        d3.metric("Recommended Overall", f"{mb['rec']}%", f"{mb['rec'] - ma['rec']:+.1f} pts")
        d4.metric("Concerns Raised", f"{mb['caut']}%", f"{mb['caut'] - ma['caut']:+.1f} pts", delta_color="inverse")

        if not run_comp["model_switches"].empty:
            sw_names = ", ".join(
                f"**{r['AI Platform']}** (`{r['Previous Model']}` → `{r['New Model']}`)"
                for _, r in run_comp["model_switches"].iterrows()
            )
            st.info(f"**Good to know:** AI platform update(s) occurred between these dates: {sw_names}.")

        with st.expander("See platform-by-platform movement"):
            st.dataframe(run_comp["platform_shift"], width="stretch", hide_index=True)

    return plat_df, topic_df
