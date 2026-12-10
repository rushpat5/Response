"""Tab 3: Competitors — Mentioned vs Recommended, Brand Lanes, #1 Stealers & Head-to-Head Matchup."""
from __future__ import annotations

import html
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from core.narrative import extract_distinctive_phrases, summarize_brand_lanes
from core.storytelling import build_competitor_story
from ui.charts import style_figure
from ui.styles import PLOTLY_CONFIG, render_brief_card, render_section_header


def render_competitors_tab(
    filtered_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    brand_benchmark: pd.DataFrame,
    comention_df: pd.DataFrame,
    mat_df: pd.DataFrame,
    brand_sentences: Dict[str, List[str]],
    language: str,
) -> pd.DataFrame:
    own_brand = brand_config["own_brand"]
    if filtered_df.empty or brand_benchmark.empty:
        st.info("No data available for the current filters.")
        return pd.DataFrame()

    lanes_df = summarize_brand_lanes(mat_df, brand_benchmark)

    bullets = build_competitor_story(own_brand, brand_benchmark, comention_df, lanes_df)
    render_brief_card("Competitor Landscape at a Glance", bullets)

    # 1. Mentioned vs. Actually Recommended Grouped Bar Chart
    with st.container(border=True):
        render_section_header(
            "Being Mentioned vs. Actually Recommended",
            "Grey = appeared anywhere in the answer • Blue = AI actively recommended the brand",
        )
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
                    "Mentioned in Answer (%)": "#CBD5E1",
                    "Actively Recommended (%)": "#2563EB",
                },
            )
            fig_c.update_traces(texttemplate="%{text:.0f}%", textposition="outside", marker_line_width=0)
            fig_c = style_figure(fig_c, height=350, show_legend=True)
            fig_c.update_layout(
                xaxis_title="",
                yaxis_title="% of AI Answers",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            fig_c.update_yaxes(range=[0, max(top_b["Mentioned In (%)"].max() * 1.18, 25)])
            st.plotly_chart(fig_c, width="stretch", config=PLOTLY_CONFIG)

    st.write("")

    # 2. What Each Brand Is Known For + #1 Displacers side by side
    col_l, col_r = st.columns([1.35, 1], gap="medium")
    with col_l:
        with st.container(border=True):
            render_section_header("What Each Brand Is 'Known For' in AI", "Top themes AI associates with each brand on generic questions")
            if not lanes_df.empty:
                st.dataframe(lanes_df, width="stretch", hide_index=True)
                with st.expander("View Full Brand × Theme Matrix"):
                    tcols = [c for c in mat_df.columns if c not in ("Brand", "Type", "Mentions Analyzed")]
                    fig_h = px.imshow(
                        mat_df.set_index("Brand")[tcols],
                        text_auto=".0f",
                        color_continuous_scale="Blues",
                        aspect="auto",
                    )
                    fig_h = style_figure(fig_h, height=max(320, 36 * len(mat_df)))
                    fig_h.update_xaxes(tickangle=-25)
                    st.plotly_chart(fig_h, width="stretch", config=PLOTLY_CONFIG)

    with col_r:
        with st.container(border=True):
            render_section_header(f"Who Takes #1 When {own_brand} Isn't First?", "Generic shopping questions won by rivals")
            if not comention_df.empty and comention_df["Takes #1 Spot on Generic Questions"].sum() > 0:
                top_disp = comention_df[comention_df["Takes #1 Spot on Generic Questions"] > 0].head(7)
                fig_d = px.bar(
                    top_disp,
                    x="Takes #1 Spot on Generic Questions",
                    y="Competitor",
                    orientation="h",
                    text="Takes #1 Spot on Generic Questions",
                    color_discrete_sequence=["#F59E0B"],
                )
                fig_d.update_traces(textposition="outside", width=0.58)
                fig_d = style_figure(fig_d, height=300)
                fig_d.update_xaxes(range=[0, top_disp["Takes #1 Spot on Generic Questions"].max() * 1.25], title="# of Generic Answers")
                fig_d.update_yaxes(title="", autorange="reversed")
                st.plotly_chart(fig_d, width="stretch", config=PLOTLY_CONFIG)
            else:
                st.info("No competitor #1 displacements in this filtered selection.")

    st.write("")

    # 3. Clean Head-to-Head Side-by-Side Brand Matchup
    rivals = [b for b in lanes_df["Brand"].tolist() if b != own_brand] if not lanes_df.empty else []
    if rivals:
        with st.container(border=True):
            render_section_header(f"Head-to-Head Matchup: {own_brand} vs. Any Competitor", "Compare what AI says and which words stand out for each brand")
            rival = st.selectbox("Choose a competitor to compare:", rivals, index=0, key="comp_matchup")
            p_own, p_riv = extract_distinctive_phrases(brand_sentences, own_brand, rival, language=language, top_k=8)

            ca, cb = st.columns(2, gap="medium")
            for col_obj, bname, words_list, is_own in [(ca, own_brand, p_own, True), (cb, rival, p_riv, False)]:
                with col_obj:
                    l_row = lanes_df[lanes_df["Brand"] == bname]
                    k1 = html.escape(str(l_row.iloc[0]["Known Most For"])) if not l_row.empty else "—"
                    k2 = html.escape(str(l_row.iloc[0]["Also Associated With"])) if not l_row.empty else "—"
                    chips_html = "".join(f'<span class="chip">{html.escape(w)}</span>' for w in words_list) or '<span style="color:#94A3B8;font-size:0.82rem;">Not enough contrast yet</span>'
                    quotes = [s for s in brand_sentences.get(bname, []) if 55 <= len(s) <= 230][:3]
                    quotes_html = "".join(f'<div class="quote-box">“{html.escape(q)}”</div>' for q in quotes)
                    card_cls = "match-card match-card-own" if is_own else "match-card match-card-rival"
                    badge_txt = "Our Brand" if is_own else "Competitor"
                    badge_cls = "pill-blue" if is_own else "pill-amber"

                    st.markdown(
                        f"""
                        <div class="{card_cls}">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                                <span style="font-size:1.18rem;font-weight:800;color:#0F172A;">{html.escape(bname)}</span>
                                <span class="{badge_cls}">{badge_txt}</span>
                            </div>
                            <div style="font-size:0.84rem;color:#475569;margin-bottom:4px;"><strong style="color:#0F172A;">Best known for:</strong> {k1}</div>
                            <div style="font-size:0.84rem;color:#475569;margin-bottom:12px;"><strong style="color:#0F172A;">Also linked to:</strong> {k2}</div>
                            <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;margin-bottom:4px;">Distinctive Words AI Uses</div>
                            <div style="margin-bottom:12px;">{chips_html}</div>
                            <div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">Typical AI Quotes</div>
                            {quotes_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    return lanes_df
