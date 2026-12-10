"""Tab 4: How LLMs Are Changing — Run A vs Run B Behavioral Drift (L4L) & Side-by-Side Diff."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from core.narrative import compute_behavior_and_narrative_drift, highlight_response_html


def render_drift_tab(
    base_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str,
    strict_l4l: bool,
) -> Optional[Dict[str, Any]]:
    """Render Run A vs Run B behavioral & narrative drift + Side-by-Side Prompt Diff Viewer."""
    st.subheader("How LLMs Are Changing: Run-over-Run Behavioral Drift")
    dates = sorted(base_df["Date_str"].unique().tolist())

    if len(dates) < 2:
        st.info(
            "Upload a file containing 2+ run dates (or upload two separate run files) "
            "to unlock Run A vs. Run B Behavioral Drift and Side-by-Side Prompt Diffs."
        )
        return None

    col_d1, col_d2, col_d3 = st.columns([1, 1, 1.4])
    with col_d1:
        date_a = st.selectbox("Baseline Run (Run A)", dates[:-1], index=max(0, len(dates) - 2), key="drift_a")
    with col_d2:
        later_dates = [d for d in dates if d > date_a] or dates
        date_b = st.selectbox("Comparison Run (Run B)", later_dates, index=len(later_dates) - 1, key="drift_b")
    with col_d3:
        bnb_filter = st.radio(
            "Drift Prompt Scope",
            ["All Prompts", "Non-Branded Only", "Branded Only"],
            horizontal=True,
            key="drift_bnb",
        )

    sub_base = base_df
    if bnb_filter == "Non-Branded Only":
        sub_base = base_df[base_df["Branded / Non-Branded"] == "Non-Branded"]
    elif bnb_filter == "Branded Only":
        sub_base = base_df[base_df["Branded / Non-Branded"] == "Branded"]

    drift = compute_behavior_and_narrative_drift(sub_base, date_a=date_a, date_b=date_b, strict_l4l=strict_l4l)
    meta = drift["l4l_meta"]

    if meta["l4l_rows"] == 0:
        st.error(
            f"Zero overlapping prompts found between **{date_a}** and **{date_b}** under current filters. "
            "Pick a different pair of dates or disable strict Like-for-Like in the sidebar."
        )
        return drift

    if strict_l4l:
        st.success(
            f"**Like-for-Like Active:** Comparing **{meta['common_prompts']:,} common prompts** "
            f"({meta['l4l_rows']:,} matched rows; excluded {meta['dropped_rows']:,} non-overlapping rows)."
        )
    else:
        st.warning(
            f"**Like-for-Like OFF:** Comparing full raw prompt sets ({meta['raw_rows']:,} total rows). "
            "Turn ON Like-for-Like in the sidebar for apples-to-apples QBR deltas."
        )

    if not drift["model_switches"].empty:
        switches_txt = ", ".join(
            f"**{r['AI Platform']}** (`{r['Previous Model']}` → `{r['New Model']}`)"
            for _, r in drift["model_switches"].iterrows()
        )
        st.warning(f"Underlying LLM Model Upgrade(s) occurred between {date_a} and {date_b}: {switches_txt}")

    # 1. Platform Behavior & Metric Shift Table
    st.markdown(f"#### Platform Behavior & Visibility Shift ({date_a} → {date_b})")
    st.dataframe(drift["platform_shift"], width="stretch", hide_index=True)

    # 2. Archetype Shift & Brand Framing Stance Shift
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("#### Response Archetype Shift (%)")
        st.dataframe(drift["archetype_shift"], width="stretch", hide_index=True)
    with col_c2:
        st.markdown(f"#### {brand_config['own_brand']} Framing Stance Shift (%)")
        st.dataframe(drift["stance_shift"], width="stretch", hide_index=True)

    st.divider()

    # 3. Movers & Shakers + Side-by-Side Before/After Prompt Diff Viewer
    paired = drift["paired_diffs"]
    st.markdown("#### Prompt-Level Movers & Shakers (Before vs. After Diff Viewer)")
    if paired.empty:
        st.info("No paired prompt x platform rows available between the selected dates.")
        return drift

    change_counts = paired["Change_Type"].value_counts().reset_index()
    change_counts.columns = ["Change Type", "Prompt x Platform Pairs"]

    fig_ch = px.bar(
        change_counts.head(10),
        x="Prompt x Platform Pairs",
        y="Change Type",
        orientation="h",
        text="Prompt x Platform Pairs",
        color="Change Type",
    )
    fig_ch.update_layout(height=300, showlegend=False, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_ch, width="stretch")

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        change_opts = ["All Changed (Excl. Stable)"] + sorted(paired["Change_Type"].unique().tolist())
        sel_change = st.selectbox("Filter by Change Type", change_opts, key="diff_change")
    with col_f2:
        plat_opts = ["All Platforms"] + sorted(paired["AI Platform"].unique().tolist())
        sel_plat = st.selectbox("Filter by Platform", plat_opts, key="diff_plat")
    with col_f3:
        topic_opts = ["All Topics"] + sorted(paired["Topic"].unique().tolist())
        sel_topic = st.selectbox("Filter by Topic", topic_opts, key="diff_topic")

    diff_view = paired.copy()
    if sel_change == "All Changed (Excl. Stable)":
        diff_view = diff_view[~diff_view["Change_Type"].str.startswith("Stable")]
    else:
        diff_view = diff_view[diff_view["Change_Type"] == sel_change]

    if sel_plat != "All Platforms":
        diff_view = diff_view[diff_view["AI Platform"] == sel_plat]
    if sel_topic != "All Topics":
        diff_view = diff_view[diff_view["Topic"] == sel_topic]

    st.caption(f"Showing {len(diff_view):,} matching prompt transitions.")
    if not diff_view.empty:
        preview_cols = [
            "AI Platform", "Topic", "Branded / Non-Branded", "Change_Type",
            "own_stance_A", "own_stance_B", "first_brand_A", "first_brand_B",
            "Word_Delta", "Prompt (English)",
        ]
        st.dataframe(diff_view[preview_cols].head(200), width="stretch", hide_index=True)

        # Interactive Side-by-Side Diff Inspector
        diff_view = diff_view.reset_index(drop=True)
        labels = [
            f"[{r['AI Platform']} | {r['Change_Type']}] {r['Prompt (English)'][:110]}"
            for _, r in diff_view.head(200).iterrows()
        ]
        sel_idx = st.selectbox("Inspect exact Before vs. After AI response:", range(len(labels)), format_func=lambda i: labels[i], key="diff_inspect")
        row = diff_view.iloc[sel_idx]

        st.markdown(f"**Prompt (English):** {row['Prompt (English)']}")
        if row["Prompt"] != row["Prompt (English)"]:
            st.caption(f"**Local Prompt:** {row['Prompt']}")
        st.caption(
            "Legend: Green = Own Brand | Amber = Competitor | Blue underline = Recommendation cue | Red underline = Caveat / Caution cue"
        )

        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown(
                f"**Run A: {date_a}** (`{row['Model_A']}`)  \n"
                f"Stance: `{row['own_stance_A']}` | Archetype: `{row['response_archetype_A']}` | "
                f"Leader: `{row['first_brand_A'] or 'None'}` | Words: `{row['word_count_A']}`"
            )
            st.markdown(highlight_response_html(row["clean_body_A"], brand_config, language), unsafe_allow_html=True)

        with right_col:
            st.markdown(
                f"**Run B: {date_b}** (`{row['Model_B']}`)  \n"
                f"Stance: `{row['own_stance_B']}` | Archetype: `{row['response_archetype_B']}` | "
                f"Leader: `{row['first_brand_B'] or 'None'}` | Words: `{row['word_count_B']}`"
            )
            st.markdown(highlight_response_html(row["clean_body_B"], brand_config, language), unsafe_allow_html=True)

    return drift
