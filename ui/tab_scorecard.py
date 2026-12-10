"""Tab 5: Nexus RAG KPI Scorecard, Competitor Co-Mentions & Citations (B.com vs 3PP)."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from core.analyzer import compute_kpi_breakdown


def _rag_badge(rag_str: str) -> str:
    if "Green" in rag_str:
        return f":green[{rag_str}]"
    if "Amber" in rag_str:
        return f":orange[{rag_str}]"
    if "Red" in rag_str:
        return f":red[{rag_str}]"
    return rag_str


def render_scorecard_tab(
    filtered_df: pd.DataFrame,
    rag_kpis: Dict[str, Any],
    brand_benchmark: pd.DataFrame,
    comention_df: pd.DataFrame,
    citations_res: Dict[str, Any],
    own_brand: str,
) -> None:
    """Render Executive RAG Scorecard, Dimensional Breakdowns, Co-Mentions, and 3PP Citations."""
    st.subheader(f"Executive Scorecard, Co-Mentions & Citations ({own_brand})")
    st.caption(
        "Transparent text-derived KPIs mapped to your Nexus RAG thresholds. "
        "Note: Nexus dashboard formulas are proprietary, so minor variances vs. Nexus UI are expected."
    )

    if not rag_kpis:
        st.info("No rows match current sidebar filters.")
        return

    # 1. KPI Cards with RAG status
    row1 = ["Brand SOV %", "Presence %", "Avg Position", "% in Position 1", "Citation SOV (B.com) %"]
    cols1 = st.columns(5)
    for col_obj, k in zip(cols1, row1):
        info = rag_kpis[k]
        val = info["value"]
        disp = f"{val}%" if "%" in k and val is not None else (str(val) if val is not None else "N/A")
        col_obj.metric(k, disp, help=f"Target: {info['target']}")
        col_obj.markdown(f"**{_rag_badge(info['rag'])}**")

    row2 = ["Recommendation Rate %", "Rec Rate (When Mentioned) %", "Brand Favorability (Proxy) %", "% Cautioned / Critiqued", "% Negative Responses"]
    cols2 = st.columns(5)
    for col_obj, k in zip(cols2, row2):
        info = rag_kpis[k]
        val = info["value"]
        disp = f"{val}%" if val is not None else "N/A"
        col_obj.metric(k, disp, help=f"Target: {info['target']}")
        col_obj.markdown(f"**{_rag_badge(info['rag'])}**")

    st.divider()

    # 2. Multi-dimensional Breakdown
    st.markdown("#### KPI Breakdown by Dimension")
    dim = st.segmented_control(
        "Break down KPIs by:",
        ["AI Platform", "Topic", "Sub-topic", "Search Intent", "Branded / Non-Branded", "Date_str"],
        default="AI Platform",
        key="scorecard_dim",
    )
    if dim:
        bd_df = compute_kpi_breakdown(filtered_df, dim)
        st.dataframe(bd_df, width="stretch", hide_index=True)

    st.divider()

    # 3. Competitor Intelligence: Mentioned vs. Recommended Scatter + Co-Mentions
    st.markdown("#### Competitor Landscape: Mentioned vs. Recommended")
    if not brand_benchmark.empty:
        plot_df = brand_benchmark[brand_benchmark["Rows Present"] > 0].copy()
        fig_sc = px.scatter(
            plot_df,
            x="Presence %",
            y="Rec Rate (When Mentioned %)",
            size="Rows Present",
            color="Role",
            text="Brand",
            hover_data=["Brand SOV %", "Avg Position", "% in Pos 1", "Cautioned / Critiqued"],
            color_discrete_map={
                "Own Brand": "#0072CE",
                "Sister / Global Brand": "#7F56D9",
                "Competitor": "#F79009",
            },
            title="Presence % vs. Recommendation Rate When Mentioned % (Bubble Size = Row Volume)",
        )
        fig_sc.update_traces(textposition="top center")
        fig_sc.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_sc, width="stretch")

        with st.expander("Full Brand Benchmark Table (Presence, SOV, Position, Stance)"):
            st.dataframe(brand_benchmark, width="stretch", hide_index=True)

    st.markdown(f"#### Competitor Co-Mentions & Positioning Relative to {own_brand}")
    if comention_df.empty:
        st.info("No competitor co-mentions found in this selection.")
    else:
        st.dataframe(comention_df, width="stretch", hide_index=True)

    st.divider()

    # 4. Citations: B.com vs Sister vs 3PP & Narrative-to-Source Linker
    st.markdown("#### Citations Intelligence: B.com vs. Sister Brand vs. 3PP Publishers")
    if citations_res["total_citations"] == 0:
        st.info("No URLs/citations detected in this filtered slice.")
        return

    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Deduplicated Row-Citations", f"{citations_res['total_citations']:,}")
    cc2.metric("B.com Citation SOV %", f"{citations_res['bcom_sov_pct']:.2f}%")
    cc3.metric("Sister / Global Domain Leakage %", f"{citations_res['sister_sov_pct']:.2f}%")

    col_cit1, col_cit2 = st.columns([1, 1.5])
    with col_cit1:
        fig_b = px.pie(
            citations_res["bucket_summary"],
            names="Bucket",
            values="Citations",
            hole=0.45,
            title="Citation Share by Domain Type",
        )
        fig_b.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_b, width="stretch")
    with col_cit2:
        st.markdown("**Top 25 Cited Domains (Punycode Decoded)**")
        st.dataframe(citations_res["domain_summary"].head(25), width="stretch", hide_index=True)

    col_3pp1, col_3pp2 = st.columns(2)
    with col_3pp1:
        st.markdown(f"**3PP Outreach Targets (High-Citation Non-Branded URLs Where {own_brand} Is Absent)**")
        st.dataframe(citations_res["third_party_opportunities"].head(25), width="stretch", hide_index=True)
    with col_3pp2:
        st.markdown(f"**Narrative-to-Source Linker: 3PP Domains Cited When {own_brand} Is Cautioned / Critiqued**")
        st.dataframe(citations_res["caution_sources"].head(25), width="stretch", hide_index=True)
