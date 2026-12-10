"""Tab 4: Surprises & Opportunities — Things Clients Might Not Have Thought Of."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from core.narrative import highlight_response_html, track_own_sublines
from core.storytelling import build_surprises_cards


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
    """Render high-value unexpected insights, AI platform quirks, Before/After spotlight & quick wins."""
    own_brand = brand_config["own_brand"]
    st.markdown("#### Interesting Things You Might Not Have Thought Of")
    st.caption("Automatically discovered blind spots, AI platform quirks, and quick-win growth opportunities in this dataset.")

    if filtered_df.empty:
        st.info("No rows match the current filters.")
        return

    # 1. Auto-Generated "Surprises & Opportunities" Cards (2-column grid)
    cards = build_surprises_cards(
        df=filtered_df,
        own_brand=own_brand,
        sister_brands=sister_brands,
        audit=audit,
        citations_res=citations_res,
        run_comp=run_comp,
    )
    if cards:
        col_a, col_b = st.columns(2)
        for idx, card in enumerate(cards):
            target_col = col_a if idx % 2 == 0 else col_b
            with target_col:
                st.markdown(
                    f"""
                    <div class="surprise-card">
                        <span class="badge-blue">{card['badge']}</span>
                        <div class="surprise-title">{card['title']}</div>
                        <div class="surprise-body">{card['body']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()

    # 2. How Different AI Platforms Answer Generic Questions
    st.markdown("#### How Each AI Platform Behaves Differently (Generic Questions)")
    st.caption("Notice how much of each platform is pure parenting advice (no brands named) vs. shopping shortlists vs. single-brand picks.")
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
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig_a.update_traces(texttemplate="%{text:.0f}%", textposition="inside")
    fig_a.update_layout(
        height=330,
        yaxis_title="",
        xaxis_title="% of Answers",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig_a, width="stretch")

    # 3. Before vs. After Spotlight (if 2+ dates exist)
    if run_comp and not run_comp["paired_diffs"].empty:
        st.divider()
        da, db = run_comp["date_a"], run_comp["date_b"]
        st.markdown(f"#### Before vs. After Spotlight: See How an AI Answer Actually Changed ({da} → {db})")
        paired = run_comp["paired_diffs"]
        changed = paired[~paired["What Changed"].isin(["No Major Change", "Not Mentioned in Either Run"])].reset_index(drop=True)
        if changed.empty:
            st.info("No major visibility or tone shifts detected on overlapping prompts between these two dates.")
        else:
            change_pick = st.selectbox(
                "Pick type of shift to inspect:",
                ["All Notable Shifts"] + sorted(changed["What Changed"].unique().tolist()),
                key="surp_ch",
            )
            sub_c = changed if change_pick == "All Notable Shifts" else changed[changed["What Changed"] == change_pick].reset_index(drop=True)
            labels = [
                f"[{r['AI Platform']} • {r['What Changed']}] {r['Prompt (English)'][:95]}"
                for _, r in sub_c.head(100).iterrows()
            ]
            pick_i = st.selectbox("Select a question:", range(len(labels)), format_func=lambda i: labels[i], key="surp_q")
            row = sub_c.iloc[pick_i]
            st.markdown(f"**Question:** {row['Prompt (English)']}")
            left_c, right_c = st.columns(2)
            with left_c:
                st.markdown(f"**Before ({da})** — *{row['own_stance_A']}* ({row['word_count_A']} words)")
                st.markdown(highlight_response_html(row["clean_body_A"], brand_config, language), unsafe_allow_html=True)
            with right_c:
                st.markdown(f"**After ({db})** — *{row['own_stance_B']}* ({row['word_count_B']} words)")
                st.markdown(highlight_response_html(row["clean_body_B"], brand_config, language), unsafe_allow_html=True)

    st.divider()

    # 4. Quick-Win 3rd-Party Articles + Product Ranges AI Pushes
    col_q1, col_q2 = st.columns([1.3, 1])
    with col_q1:
        st.markdown(f"#### Quick-Win PR / 3rd-Party Articles Where {own_brand} Is Missing")
        opp = citations_res.get("third_party_opportunities", pd.DataFrame())
        if opp.empty:
            st.info("No missing 3rd-party citation targets found in this filtered slice.")
        else:
            st.dataframe(
                opp.head(15).rename(columns={"Citations_Without_Own": "Times AI Cited", "Top_Topic": "Topic"}),
                width="stretch",
                hide_index=True,
                column_config={"URL": st.column_config.LinkColumn("Article URL")},
            )

    with col_q2:
        st.markdown(f"#### Which {own_brand} Product Ranges AI Talks About")
        sl_df = track_own_sublines(filtered_df, sub_lines)
        if sl_df.empty:
            st.info(f"No specific {own_brand} product range names detected here.")
        else:
            fig_sl = px.bar(
                sl_df.head(8),
                x="% of Our Mentions",
                y="Product Range",
                orientation="h",
                text="% of Our Mentions",
                color_discrete_sequence=["#0066CC"],
            )
            fig_sl.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
            fig_sl.update_layout(
                height=320,
                yaxis=dict(title="", autorange="reversed"),
                xaxis_title="% of Answers Mentioning Us",
                margin=dict(l=10, r=25, t=10, b=10),
            )
            st.plotly_chart(fig_sl, width="stretch")
