"""Tab 1: Why We Win or Lose — Sub-Topic Shutout Matrix & Winning-vs-Losing Platform Inspector."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from core.forensics import build_prompt_action_queue, build_subtopic_battleground, highlight_forensic_html
from ui.charts import style_figure
from ui.styles import PLOTLY_CONFIG, render_kpi_card, render_section_header


def render_battleground_tab(
    snapshot_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    own_brand = brand_config["own_brand"]
    nb_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"].copy()
    if nb_df.empty:
        st.info("No Non-Branded (generic) questions in this filter selection. Switch scope or widen filters to diagnose shutouts.")
        return pd.DataFrame(), pd.DataFrame()

    battle_df = build_subtopic_battleground(nb_df)
    queue_df = build_prompt_action_queue(nb_df)

    # 1. Response Outcome Breakdown Strip (Pure Diagnostic — NOT a generic scorecard)
    n = len(nb_df)
    shutouts = int((nb_df["outcome"] == "Shutout (Competitors Only)").sum())
    behind = int((nb_df["outcome"] == "Contested — Behind Competitor").sum())
    win1 = int(nb_df["outcome"].str.startswith(("Exclusive", "Contested — We're Named #1")).sum())
    edu = int((nb_df["outcome"] == "Educational Only (0 Brands)").sum())

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_kpi_card("Competitor Shutouts", f"{shutouts:,}", f"{shutouts/n*100:.1f}% of generic", "red", f"Rivals named, {own_brand} completely missing")
    with c2:
        render_kpi_card("Behind a Competitor", f"{behind:,}", f"{behind/n*100:.1f}% of generic", "amber", f"{own_brand} named, but a rival is #1")
    with c3:
        render_kpi_card("Winning #1 / Exclusive", f"{win1:,}", f"{win1/n*100:.1f}% of generic", "green", f"{own_brand} leads or owns the answer")
    with c4:
        render_kpi_card("Educational Only (0 Brands)", f"{edu:,}", f"{edu/n*100:.1f}% of generic", "blue", "AI gave parenting advice without naming brands")

    st.write("")

    # 2. Sub-Topic Battleground (Where exactly are we getting shut out?)
    with st.container(border=True):
        render_section_header(
            "Sub-Topic Battleground (Non-Branded Answers)",
            "Sorted by Competitor Shutout % — pinpoints the exact sub-topics dragging down your Nexus numbers",
        )
        if not battle_df.empty:
            top_bleed = battle_df.head(12).copy()
            top_bleed["Label"] = top_bleed["Topic"].str.replace(r"^\d+\.\s*", "", regex=True) + " → " + top_bleed["Sub-topic"].str.replace(r"^\d+\.\s*", "", regex=True)
            melt_df = top_bleed[["Label", "Shutout % (0 Us, Rivals Win)", "Behind Rival %", "We Win #1 / Exclusive %", "Educational (0 Brands) %"]].melt(
                id_vars="Label", var_name="Outcome", value_name="%"
            )
            fig = px.bar(
                melt_df,
                x="%",
                y="Label",
                color="Outcome",
                orientation="h",
                barmode="stack",
                color_discrete_map={
                    "Shutout % (0 Us, Rivals Win)": "#E11D48",
                    "Behind Rival %": "#F59E0B",
                    "We Win #1 / Exclusive %": "#10B981",
                    "Educational (0 Brands) %": "#E2E8F0",
                },
            )
            fig.update_traces(marker_line_width=0)
            fig = style_figure(fig, height=max(340, 34 * len(top_bleed)), show_legend=True)
            fig.update_layout(
                xaxis_title="% of Non-Branded Answers",
                yaxis=dict(title="", autorange="reversed"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
            )
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

            st.dataframe(battle_df, width="stretch", hide_index=True)

    st.write("")

    # 3. 0/N to N/N Prompt Action Queue + Winning Platform vs. Losing Platform Side-by-Side Comparison
    with st.container(border=True):
        render_section_header(
            "Prompt Diagnosis: Winning Platform vs. Losing Platform",
            "Pick any Shutout (0 platforms) or Split Prompt (won on some platforms, lost on others) to compare exact answers & cited sources",
        )
        if queue_df.empty:
            return battle_df, queue_df

        cf1, cf2 = st.columns([1.2, 1])
        with cf1:
            b_opts = ["Total Shutout (0 Platforms)", "Winnable Split (Platform Gap)", "All Non-Branded Prompts"]
            sel_bkt = st.selectbox("Focus on:", b_opts, index=1 if (queue_df["Bucket"] == "Winnable Split (Platform Gap)").any() else 0, key="q_bkt")
        with cf2:
            sub_opts = ["All Sub-topics"] + sorted(queue_df["Sub-topic"].unique().tolist())
            sel_sub = st.selectbox("Filter Sub-topic:", sub_opts, key="q_sub")

        qview = queue_df.copy()
        if sel_bkt != "All Non-Branded Prompts":
            qview = qview[qview["Bucket"] == sel_bkt]
        if sel_sub != "All Sub-topics":
            qview = qview[qview["Sub-topic"] == sel_sub]
        qview = qview.reset_index(drop=True)

        st.caption(f"Showing **{len(qview):,}** prompts.")
        if qview.empty:
            st.info("No prompts match that filter.")
            return battle_df, queue_df

        show_q = ["Bucket", "Sub-topic", "Our Platforms", "Top Rival Leader", "Winning Platforms", "Lost to Rival On", "Prompt (English)"]
        st.dataframe(qview[show_q].head(100), width="stretch", hide_index=True)

        # Interactive Side-by-Side Platform Comparison for Selected Prompt
        p_labels = [
            f"[{r['Our Platforms']} • {r['Sub-topic']}] {r['Prompt (English)'][:105]}"
            for _, r in qview.head(100).iterrows()
        ]
        sel_idx = st.selectbox("Inspect exact answers across platforms for a prompt:", range(len(p_labels)), format_func=lambda i: p_labels[i], key="q_pick")
        chosen_key = qview.iloc[sel_idx]["Prompt_Key"]
        prompt_rows = nb_df[nb_df["Prompt_Key"] == chosen_key].drop_duplicates(subset=["AI Platform"]).reset_index(drop=True)

        st.markdown(f"**Prompt (English):** {qview.iloc[sel_idx]['Prompt (English)']}")
        if qview.iloc[sel_idx]["Local Prompt"] != qview.iloc[sel_idx]["Prompt (English)"]:
            st.caption(f"**Local Prompt:** {qview.iloc[sel_idx]['Local Prompt']}")

        plats_avail = prompt_rows["AI Platform"].tolist()
        if len(plats_avail) >= 2:
            # Default Left = first winning platform (if any), Right = first losing/shutout platform (if any)
            win_list = prompt_rows.loc[prompt_rows["own_present"], "AI Platform"].tolist()
            lose_list = prompt_rows.loc[~prompt_rows["own_present"], "AI Platform"].tolist()
            def_left = plats_avail.index(win_list[0]) if win_list else 0
            def_right = plats_avail.index(lose_list[0]) if lose_list else min(1, len(plats_avail) - 1)

            pl1, pl2 = st.columns(2, gap="medium")
            with pl1:
                p_left = st.selectbox("Left Platform (e.g. Winning):", plats_avail, index=def_left, key="plat_l")
                r_l = prompt_rows[prompt_rows["AI Platform"] == p_left].iloc[0]
                doms_l = r_l["cited_domains"].replace("|", ", ") or "No links cited"
                st.caption(f"**Outcome:** {r_l['outcome']} • **Leader:** {r_l['first_brand'] or 'None'} • **Sources:** `{doms_l[:140]}`")
                st.markdown(highlight_forensic_html(r_l["clean_body"], brand_config, language), unsafe_allow_html=True)

            with pl2:
                p_right = st.selectbox("Right Platform (e.g. Shutout / Losing):", plats_avail, index=def_right, key="plat_r")
                r_r = prompt_rows[prompt_rows["AI Platform"] == p_right].iloc[0]
                doms_r = r_r["cited_domains"].replace("|", ", ") or "No links cited"
                st.caption(f"**Outcome:** {r_r['outcome']} • **Leader:** {r_r['first_brand'] or 'None'} • **Sources:** `{doms_r[:140]}`")
                st.markdown(highlight_forensic_html(r_r["clean_body"], brand_config, language), unsafe_allow_html=True)
        elif len(plats_avail) == 1:
            r0 = prompt_rows.iloc[0]
            st.markdown(highlight_forensic_html(r0["clean_body"], brand_config, language), unsafe_allow_html=True)

    return battle_df, queue_df
