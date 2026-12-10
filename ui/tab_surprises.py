"""Tab 4: Surprises & Opportunities — Unexpected Insights, Platform Quirks, Before/After & Quick Wins."""
from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from core.narrative import highlight_response_html, track_own_sublines
from core.storytelling import build_surprises_cards
from ui.charts import style_figure
from ui.styles import PLOTLY_CONFIG, _md_inline_to_html, render_section_header


def render_surprises_tab(
    filtered_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    sister_brands: List[str],
    sub_lines: List[str],
    audit: Dict[str, Any],
    citations_res: Dict[str, Any],
    run_comp: Optional[Dict[str, Any]],
    language: str,
) -> None:
    own_brand = brand_config["own_brand"]
    render_section_header(
        "Things You Might Not Have Thought Of",
        "Auto-discovered blind spots, AI platform quirks, and fast-acting content & PR opportunities",
    )

    if filtered_df.empty:
        st.info("No rows match the current filters.")
        return

    # 1. Clean 2-column Insight Cards
    cards = build_surprises_cards(
        df=filtered_df,
        own_brand=own_brand,
        sister_brands=sister_brands,
        audit=audit,
        citations_res=citations_res,
        run_comp=run_comp,
    )
    if cards:
        col_a, col_b = st.columns(2, gap="medium")
        for idx, card in enumerate(cards):
            target_col = col_a if idx % 2 == 0 else col_b
            pill = "pill-amber" if "Leakage" in card["badge"] or "Shift" in card["badge"] else ("pill-green" if "Quick Win" in card["badge"] or "Protected" in card["badge"] else "pill-blue")
            with target_col:
                st.markdown(
                    f"""
                    <div class="insight-card">
                        <span class="{pill}">{html.escape(card['badge'])}</span>
                        <div class="insight-title">{html.escape(card['title'])}</div>
                        <div class="insight-body">{_md_inline_to_html(card['body'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.write("")

    # 2. How Each AI Platform Behaves Differently
    with st.container(border=True):
        render_section_header(
            "How Each AI Platform Answers Generic Questions Differently",
            "Shows which platforms give pure parenting advice (no brands) vs. shopping shortlists vs. single-brand picks",
        )
        nb = filtered_df[filtered_df["Branded / Non-Branded"] == "Non-Branded"]
        use_df = nb if not nb.empty else filtered_df
        arch_ct = (pd.crosstab(use_df["AI Platform"], use_df["response_archetype"], normalize="index") * 100).round(1)
        arch_long = arch_ct.reset_index().melt(id_vars="AI Platform", var_name="Answer Style", value_name="%")
        fig_a = px.bar(
            arch_long,
            x="%",
            y="AI Platform",
            color="Answer Style",
            orientation="h",
            barmode="stack",
            text="%",
            color_discrete_sequence=["#CBD5E1", "#2563EB", "#0D9488", "#F59E0B", "#8B5CF6", "#94A3B8"],
        )
        fig_a.update_traces(texttemplate="%{text:.0f}%", textposition="inside", marker_line_width=0)
        fig_a = style_figure(fig_a, height=320, show_legend=True)
        fig_a.update_layout(
            yaxis_title="",
            xaxis_title="% of Answers",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
        )
        st.plotly_chart(fig_a, width="stretch", config=PLOTLY_CONFIG)

    # 3. Before vs. After Spotlight (when 2+ dates exist)
    if run_comp and not run_comp["paired_diffs"].empty:
        st.write("")
        da, db = run_comp["date_a"], run_comp["date_b"]
        with st.container(border=True):
            render_section_header(
                f"Before vs. After Spotlight ({da} → {db})",
                "See side-by-side how an AI platform actually rewrote its answer to the exact same question",
            )
            paired = run_comp["paired_diffs"]
            changed = paired[~paired["What Changed"].isin(["No Major Change", "Not Mentioned in Either Run"])].reset_index(drop=True)
            if changed.empty:
                st.info("No major visibility or tone shifts detected on overlapping prompts between these two dates.")
            else:
                cf1, cf2 = st.columns([1, 2])
                with cf1:
                    change_pick = st.selectbox("Type of shift:", ["All Notable Shifts"] + sorted(changed["What Changed"].unique().tolist()), key="surp_ch")
                sub_c = changed if change_pick == "All Notable Shifts" else changed[changed["What Changed"] == change_pick].reset_index(drop=True)
                labels = [f"[{r['AI Platform']} • {r['What Changed']}] {r['Prompt (English)'][:90]}" for _, r in sub_c.head(100).iterrows()]
                with cf2:
                    pick_i = st.selectbox("Pick a question:", range(len(labels)), format_func=lambda i: labels[i], key="surp_q")
                row = sub_c.iloc[pick_i]
                st.markdown(f"**Question:** {row['Prompt (English)']}")
                lc, rc = st.columns(2, gap="medium")
                with lc:
                    st.caption(f"**Before ({da})** — {row['own_stance_A']} • {row['word_count_A']} words")
                    st.markdown(highlight_response_html(row["clean_body_A"], brand_config, language), unsafe_allow_html=True)
                with rc:
                    st.caption(f"**After ({db})** — {row['own_stance_B']} • {row['word_count_B']} words")
                    st.markdown(highlight_response_html(row["clean_body_B"], brand_config, language), unsafe_allow_html=True)

    st.write("")

    # 4. Quick-Win 3rd-Party Articles + Product Ranges AI Pushes
    col_q1, col_q2 = st.columns([1.35, 1], gap="medium")
    with col_q1:
        with st.container(border=True):
            render_section_header(
                f"Quick-Win PR Targets Where {own_brand} Is Missing",
                "External articles AI cites heavily on generic questions that don't mention our brand yet",
            )
            opp = citations_res.get("third_party_opportunities", pd.DataFrame())
            if opp.empty:
                st.info("No missing 3rd-party article targets found in this filtered selection.")
            else:
                st.dataframe(
                    opp.head(15).rename(columns={"Citations_Without_Own": "Times Cited", "Top_Topic": "Topic"}),
                    width="stretch",
                    hide_index=True,
                    column_config={"URL": st.column_config.LinkColumn("Article Link")},
                )

    with col_q2:
        with st.container(border=True):
            render_section_header(f"Which {own_brand} Ranges AI Pushes Most", "Share of our brand mentions naming each product line")
            sl_df = track_own_sublines(filtered_df, sub_lines)
            if sl_df.empty:
                st.info(f"No specific {own_brand} sub-line names detected here.")
            else:
                fig_sl = px.bar(
                    sl_df.head(8),
                    x="% of Our Mentions",
                    y="Product Range",
                    orientation="h",
                    text="% of Our Mentions",
                    color_discrete_sequence=["#2563EB"],
                )
                fig_sl.update_traces(texttemplate="%{text:.0f}%", textposition="outside", width=0.58)
                fig_sl = style_figure(fig_sl, height=310)
                fig_sl.update_xaxes(range=[0, max(sl_df["% of Our Mentions"].max() * 1.25, 25)], title="")
                fig_sl.update_yaxes(title="", autorange="reversed")
                st.plotly_chart(fig_sl, width="stretch", config=PLOTLY_CONFIG)
