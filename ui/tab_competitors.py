"""Tab 3: Competitors — Mentioned vs. Recommended, What Each Rival Owns & Side-by-Side Matchup."""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from core.narrative import extract_distinctive_phrases, summarize_brand_lanes
from core.storytelling import build_competitor_story


def render_competitors_tab(
    filtered_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    brand_benchmark: pd.DataFrame,
    comention_df: pd.DataFrame,
    mat_df: pd.DataFrame,
    brand_sentences: Dict[str, List[str]],
    language: str,
) -> pd.DataFrame:
    """Render clear, jargon-free competitor overview for brand managers."""
    own_brand = brand_config["own_brand"]
    if filtered_df.empty or brand_benchmark.empty:
        st.info("No data available for the current filters.")
        return pd.DataFrame()

    lanes_df = summarize_brand_lanes(mat_df, brand_benchmark)

    # 1. Plain-English Competitor Story Box
    bullets = build_competitor_story(own_brand, brand_benchmark, comention_df, lanes_df)
    with st.container(border=True):
        st.markdown("#### What's Up With Competitors")
        for b in bullets:
            st.markdown(f"- {b}")

    st.write("")

    # 2. Clean Grouped Bar Chart: Mentioned vs. Actually Recommended (Top 8 Brands)
    st.markdown("#### Being Mentioned vs. Actually Recommended (Top Brands)")
    st.caption("A brand can appear in lots of answers without AI actually recommending it. Here is who AI recommends most:")
    top_b = brand_benchmark[brand_benchmark["Answers Mentioned"] > 0].head(8).copy()
    if not top_b.empty:
        chart_df = top_b[["Brand", "Mentioned In (%)", "Recommended (% of All)"]].melt(
            id_vars="Brand", var_name="Metric", value_name="Percentage"
        )
        chart_df["Metric"] = chart_df["Metric"].replace({
            "Mentioned In (%)": "Mentioned in Answer (%)",
            "Recommended (% of All)": "Actively Recommended (%)",
        })
        fig_c = px.bar(
            chart_df,
            x="Brand",
            y="Percentage",
            color="Metric",
            barmode="group",
            text="Percentage",
            color_discrete_map={
                "Mentioned in Answer (%)": "#98A2B3",
                "Actively Recommended (%)": "#0066CC",
            },
        )
        fig_c.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
        fig_c.update_layout(
            height=360,
            xaxis_title="",
            yaxis_title="% of AI Answers",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=25, b=10),
        )
        st.plotly_chart(fig_c, width="stretch")

    st.divider()

    # 3. Plain-English "What Each Brand Is Known For" Table
    st.markdown("#### What Each Brand Is 'Known For' in AI Answers")
    st.caption("Based on the actual words AI uses in sentences about each brand on generic questions.")
    if not lanes_df.empty:
        st.dataframe(lanes_df, width="stretch", hide_index=True)

        # Optional deep-dive heatmap tucked cleanly inside an expander so the main view stays effortless
        with st.expander("Advanced View: Full Brand × Theme Comparison Heatmap"):
            theme_cols = [c for c in mat_df.columns if c not in ("Brand", "Type", "Mentions Analyzed")]
            fig_h = px.imshow(
                mat_df.set_index("Brand")[theme_cols],
                text_auto=".0f",
                color_continuous_scale="Blues",
                aspect="auto",
                labels=dict(x="Theme", y="Brand", color="%"),
            )
            fig_h.update_layout(height=max(340, 38 * len(mat_df)), xaxis_tickangle=-25, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_h, width="stretch")

    # 4. Who Steals #1 on Generic Questions
    if not comention_df.empty:
        st.divider()
        st.markdown(f"#### Who Takes the #1 Spot When {own_brand} Isn't First? (Generic Questions)")
        top_disp = comention_df[comention_df["Takes #1 Spot on Generic Questions"] > 0].head(8)
        if not top_disp.empty:
            col_d1, col_d2 = st.columns([1.1, 1.3])
            with col_d1:
                fig_d = px.bar(
                    top_disp,
                    x="Takes #1 Spot on Generic Questions",
                    y="Competitor",
                    orientation="h",
                    text="Takes #1 Spot on Generic Questions",
                    color_discrete_sequence=["#F79009"],
                )
                fig_d.update_traces(textposition="outside")
                fig_d.update_layout(
                    height=300,
                    yaxis=dict(title="", autorange="reversed"),
                    xaxis_title="# of Generic Answers Won by Competitor",
                    margin=dict(l=10, r=25, t=10, b=10),
                )
                st.plotly_chart(fig_d, width="stretch")
            with col_d2:
                st.dataframe(
                    comention_df[["Competitor", "Appears Alongside Us", "Named Before Us (%)", "Takes #1 Spot on Generic Questions"]].head(10),
                    width="stretch",
                    hide_index=True,
                )

    # 5. Clean Head-to-Head Side-by-Side Brand Matchup
    st.divider()
    rivals = [b for b in lanes_df["Brand"].tolist() if b != own_brand] if not lanes_df.empty else []
    if rivals:
        st.markdown(f"#### Head-to-Head: How AI Talks About {own_brand} vs. a Rival")
        rival = st.selectbox("Pick a competitor to compare side-by-side:", rivals, index=0, key="comp_matchup")
        p_own, p_riv = extract_distinctive_phrases(brand_sentences, own_brand, rival, language=language, top_k=8)

        ca, cb = st.columns(2)
        for col_obj, bname, words_list in [(ca, own_brand, p_own), (cb, rival, p_riv)]:
            with col_obj:
                with st.container(border=True):
                    st.markdown(f"### {bname}")
                    l_row = lanes_df[lanes_df["Brand"] == bname]
                    if not l_row.empty:
                        st.markdown(f"**Best known for:** {l_row.iloc[0]['What AI Associates It With Most']}")
                        st.markdown(f"**Also linked to:** {l_row.iloc[0]['Secondary Association']}")
                    if words_list:
                        st.markdown("**Words AI uses more for this brand:** " + ", ".join(f"`{w}`" for w in words_list))
                    st.markdown("**Typical AI quotes:**")
                    quotes = [s for s in brand_sentences.get(bname, []) if 55 <= len(s) <= 240][:3]
                    for q in quotes:
                        st.markdown(f"> {q}")

    return lanes_df
