"""Tab 2: What AI Says — Brand vs. Competitor Framing, Personas & Sub-Lines."""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from core.narrative import (
    build_brand_narrative_matrix,
    extract_distinctive_phrases,
    track_own_sublines,
)


def render_narrative_tab(
    filtered_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    brand_benchmark: pd.DataFrame,
    language: str,
    sub_lines: List[str],
) -> pd.DataFrame:
    """Render Brand vs. Competitor Narrative Heatmap, Side-by-Side Persona Comparison & Sub-lines."""
    own_brand = brand_config["own_brand"]
    st.subheader(f"What AI Says: {own_brand} vs. Competitors")
    st.caption(
        "Isolates every sentence and bullet mentioning each brand (strictly after stripping URLs and References) "
        "to reveal the narrative positioning, strengths, caveats, and distinctive phrasing LLMs assign to each brand."
    )

    if filtered_df.empty:
        st.info("No rows match the current sidebar filters.")
        return pd.DataFrame()

    col_opt1, col_opt2 = st.columns([1, 2])
    with col_opt1:
        top_n = st.slider("Brands to display in Narrative Heatmap", 4, 18, 10, key="narr_top_n")
    with col_opt2:
        scope_choice = st.radio(
            "Prompt scope for brand narrative comparison",
            ["All Filtered Prompts", "Non-Branded Only (Recommended for Competitor Framing)", "Branded Only"],
            horizontal=True,
            index=1,
            key="narr_scope",
        )

    work_df = filtered_df
    if scope_choice.startswith("Non-Branded"):
        work_df = filtered_df[filtered_df["Branded / Non-Branded"] == "Non-Branded"]
    elif scope_choice == "Branded Only":
        work_df = filtered_df[filtered_df["Branded / Non-Branded"] == "Branded"]

    if work_df.empty:
        st.warning("No rows available for that prompt scope. Switch scope or widen sidebar filters.")
        return pd.DataFrame()

    mat_df, brand_sentences = build_brand_narrative_matrix(
        work_df,
        brand_config=brand_config,
        language=language,
        top_n_brands=top_n,
        min_sentences=3,
    )

    if mat_df.empty:
        st.warning("Not enough brand-mentioning sentences in this filtered slice to build a narrative matrix.")
        return mat_df

    # 1. Narrative Framing Heatmap
    st.markdown("#### Brand Positioning Heatmap (% of Brand-Mentioning Sentences Containing Each Theme)")
    theme_cols = [c for c in mat_df.columns if c not in ("Brand", "Role", "Brand Sentences")]
    heat_data = mat_df.set_index("Brand")[theme_cols]

    fig_heat = px.imshow(
        heat_data,
        text_auto=".1f",
        color_continuous_scale="Blues",
        aspect="auto",
        labels=dict(x="Narrative Theme", y="Brand", color="% of Sentences"),
    )
    fig_heat.update_layout(
        height=max(360, 42 * len(heat_data)),
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_tickangle=-25,
    )
    st.plotly_chart(fig_heat, width="stretch")

    with st.expander("View Full Brand Narrative Matrix Table (with Sentence Counts)"):
        st.dataframe(mat_df, width="stretch", hide_index=True)

    st.divider()

    # 2. Side-by-Side Brand Persona Comparison
    st.markdown(f"#### Side-by-Side Brand Persona Comparison: {own_brand} vs. Any Competitor")
    available_brands = mat_df["Brand"].tolist()
    competitors_only = [b for b in available_brands if b != own_brand]

    if not competitors_only:
        st.info("Select at least one competitor in the Coverage tab to run head-to-head persona comparisons.")
    else:
        comp_choice = st.selectbox("Compare against competitor:", competitors_only, index=0, key="persona_comp")

        # Stance breakdown comparison chart
        bench_sub = brand_benchmark[brand_benchmark["Brand"].isin([own_brand, comp_choice])].copy()
        if not bench_sub.empty:
            stance_cols = ["Unqualified Rec", "Rec w/ Caveat", "Cautioned / Critiqued", "Neutral / Factual"]
            stance_pct_rows = []
            for _, r in bench_sub.iterrows():
                tot = sum(int(r[c]) for c in stance_cols)
                for c in stance_cols:
                    stance_pct_rows.append({
                        "Brand": r["Brand"],
                        "Stance": c,
                        "Share %": round(int(r[c]) / tot * 100, 1) if tot else 0.0,
                        "Rows": int(r[c]),
                    })
            fig_stance = px.bar(
                pd.DataFrame(stance_pct_rows),
                x="Share %",
                y="Brand",
                color="Stance",
                orientation="h",
                text="Share %",
                color_discrete_map={
                    "Unqualified Rec": "#12B76A",
                    "Rec w/ Caveat": "#2E90FA",
                    "Cautioned / Critiqued": "#F04438",
                    "Neutral / Factual": "#98A2B3",
                },
                title="How LLMs Present Each Brand When Mentioned (Stance Split %)",
            )
            fig_stance.update_layout(height=240, margin=dict(l=10, r=10, t=40, b=10), barmode="stack")
            st.plotly_chart(fig_stance, width="stretch")

        # Persona Cards + Distinctive TF-IDF Phrases + Verbatim Snippets
        phrases_own, phrases_comp = extract_distinctive_phrases(brand_sentences, own_brand, comp_choice, language=language, top_k=10)

        col_a, col_b = st.columns(2)
        for col_obj, b_name, p_list in [(col_a, own_brand, phrases_own), (col_b, comp_choice, phrases_comp)]:
            with col_obj:
                st.markdown(f"##### {b_name}")
                b_row = mat_df[mat_df["Brand"] == b_name]
                if not b_row.empty:
                    scores = {t: float(b_row.iloc[0][t]) for t in theme_cols}
                    top3 = sorted(scores.items(), key=lambda x: -x[1])[:3]
                    st.markdown(
                        "**Top 3 Narrative Lanes:** "
                        + " | ".join([f"**{t}** ({v:.1f}%)" for t, v in top3])
                    )
                    st.caption(f"Based on {int(b_row.iloc[0]['Brand Sentences']):,} brand-mentioning sentences.")

                if p_list:
                    st.markdown("**Distinctive Words / Phrases Over-Indexed vs. Rival:**")
                    st.write(", ".join([f"`{w}`" for w, _ in p_list]))

                st.markdown("**Sample Verbatim Sentences:**")
                samples = [s for s in brand_sentences.get(b_name, []) if 55 <= len(s) <= 280][:4]
                for s in samples:
                    st.markdown(f"> {s}")

    st.divider()

    # 3. Own Brand Sub-Line / SKU Narrative Tracker
    st.markdown(f"#### {own_brand} Product Sub-Line Visibility & Recommendation Rate")
    subline_df = track_own_sublines(filtered_df, own_brand=own_brand, sub_lines=sub_lines)
    if subline_df.empty:
        st.info(f"No configured {own_brand} sub-lines detected in the filtered slice.")
    else:
        col_s1, col_s2 = st.columns([1.2, 1])
        with col_s1:
            fig_sl = px.bar(
                subline_df.head(10),
                x="% of Own-Brand Rows",
                y="Sub-Line",
                orientation="h",
                color="Rec Rate %",
                color_continuous_scale="Teal",
                text="% of Own-Brand Rows",
                title=f"Which {own_brand} Ranges LLMs Push Most",
            )
            fig_sl.update_layout(height=340, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_sl, width="stretch")
        with col_s2:
            st.dataframe(subline_df, width="stretch", hide_index=True)

    return mat_df
