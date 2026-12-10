"""Tab 1: What's Happening — Executive Brief, Modern KPI Cards, Clean Charts & Fair Run Trend."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from core.analyzer import compute_simple_breakdown
from core.storytelling import build_whats_happening_story
from ui.charts import style_figure
from ui.styles import PLOTLY_CONFIG, render_brief_card, render_delta_card, render_kpi_card, render_section_header


def render_happening_tab(
    filtered_df: pd.DataFrame,
    kpis: Dict[str, Any],
    own_brand: str,
    run_comp: Optional[Dict[str, Any]],
    fair_l4l: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if filtered_df.empty or not kpis:
        st.info("No AI answers match the current filters. Try switching back to 'All Questions' or widening your filters.")
        return pd.DataFrame(), pd.DataFrame()

    # 1. Unified Executive Brief Card
    bullets = build_whats_happening_story(filtered_df, kpis, own_brand, run_comp=run_comp)
    render_brief_card(f"Executive Summary — {own_brand}", bullets)

    # 2. Four Elevated KPI Cards (with Branded vs Generic context!)
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        p = kpis["presence"]
        sub = f"Generic: {p['nb']}% • Branded: {p['br']}%" if (p.get("nb") is not None and p.get("br") is not None) else p["target"]
        render_kpi_card("AI Visibility (Presence)", f"{p['value']}%", p["status"][0], p["status"][1], f"{sub}  |  {p['target']}")
    with c2:
        p1 = kpis["pos1"]
        sub1 = f"Generic: {p1['nb']}% • Branded: {p1['br']}%" if (p1.get("nb") is not None and p1.get("br") is not None) else p1["target"]
        render_kpi_card("Named First (#1 Spot)", f"{p1['value']}%", p1["status"][0], p1["status"][1], f"{sub1}  |  {p1['target']}")
    with c3:
        sov = kpis["brand_sov"]
        render_kpi_card("Share of Brand Voice", f"{sov['value']}%", sov["status"][0], sov["status"][1], f"Share of all brand mentions  |  {sov['target']}")
    with c4:
        cit = kpis["citation_sov"]
        render_kpi_card("Brand Website Links", f"{cit['value']}%", cit["status"][0], cit["status"][1], f"AI citations to our website  |  {cit['target']}")

    st.write("")

    # 3. Two Clean Editorial Charts Inside White Cards
    plat_df = compute_simple_breakdown(filtered_df, "AI Platform")
    topic_df = compute_simple_breakdown(filtered_df, "Topic")

    col_l, col_r = st.columns(2, gap="medium")
    with col_l:
        with st.container(border=True):
            render_section_header("Visibility by AI Platform", f"% of answers mentioning {own_brand} on each platform")
            fig_p = px.bar(
                plat_df,
                x="Visible (%)",
                y="AI Platform",
                orientation="h",
                text="Visible (%)",
                color_discrete_sequence=["#2563EB"],
            )
            fig_p.update_traces(texttemplate="%{text:.0f}%", textposition="outside", marker_line_width=0, width=0.58)
            fig_p = style_figure(fig_p, height=300)
            fig_p.update_xaxes(range=[0, 112], title="")
            fig_p.update_yaxes(title="", autorange="reversed")
            st.plotly_chart(fig_p, width="stretch", config=PLOTLY_CONFIG)

    with col_r:
        with st.container(border=True):
            render_section_header("Visibility by Parenting Topic", "Where our brand appears most vs. least")
            fig_t = px.bar(
                topic_df.head(10),
                x="Visible (%)",
                y="Topic",
                orientation="h",
                text="Visible (%)",
                color_discrete_sequence=["#0F172A"],
            )
            fig_t.update_traces(texttemplate="%{text:.0f}%", textposition="outside", marker_line_width=0, width=0.58)
            fig_t = style_figure(fig_t, height=300)
            fig_t.update_xaxes(range=[0, 112], title="")
            fig_t.update_yaxes(title="", autorange="reversed")
            st.plotly_chart(fig_t, width="stretch", config=PLOTLY_CONFIG)

    with st.expander("View detailed numbers by Platform & Topic"):
        ta, tb = st.columns(2)
        ta.dataframe(plat_df, width="stretch", hide_index=True)
        tb.dataframe(topic_df, width="stretch", hide_index=True)

    # 4. Fair Apples-to-Apples Trend Strip (if comparing 2 dates)
    if run_comp and run_comp["meta"]["l4l_rows"] > 0:
        st.write("")
        da, db = run_comp["date_a"], run_comp["date_b"]
        with st.container(border=True):
            fair_note = (
                f"Fair Apples-to-Apples check on the exact same {run_comp['meta']['common_prompts']:,} questions asked in both runs."
                if fair_l4l
                else "Apples-to-Apples fairness is turned OFF in the sidebar."
            )
            render_section_header(f"What Changed: {da} → {db}", fair_note)
            ma, mb = run_comp["metrics_a"], run_comp["metrics_b"]
            d1, d2, d3, d4 = st.columns(4, gap="small")
            with d1:
                render_delta_card("AI Visibility", f"{mb['pres']}%", mb["pres"] - ma["pres"])
            with d2:
                render_delta_card("Named First (#1)", f"{mb['pos1']}%", mb["pos1"] - ma["pos1"])
            with d3:
                render_delta_card("Actively Recommended", f"{mb['rec']}%", mb["rec"] - ma["rec"])
            with d4:
                render_delta_card("Concerns Raised", f"{mb['caut']}%", mb["caut"] - ma["caut"], invert=True)

            if not run_comp["model_switches"].empty:
                sw_names = ", ".join(
                    f"**{r['AI Platform']}** (`{r['Previous Model']}` → `{r['New Model']}`)"
                    for _, r in run_comp["model_switches"].iterrows()
                )
                st.caption(f"Note: Behind-the-scenes AI model update(s) occurred between these dates: {sw_names}.")

            with st.expander("See platform-by-platform movement"):
                st.dataframe(run_comp["platform_shift"], width="stretch", hide_index=True)

    return plat_df, topic_df
