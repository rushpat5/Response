"""Tab 4: Before vs. After Diffs — Exact Text Changes, Dropped vs. New Cited Websites & Behavior Shift."""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from core.forensics import compute_forensic_run_diff, highlight_forensic_html
from ui.styles import render_section_header


def render_diff_tab(
    filtered_all_dates: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str,
    fair_l4l: bool,
) -> Optional[Dict[str, Any]]:
    dates = sorted(filtered_all_dates["Date_str"].unique().tolist())
    if len(dates) < 2:
        st.info("Upload a file with 2+ run dates (or upload two Nexus run files) to unlock Before vs. After Response & URL Diffs.")
        return None

    with st.container(border=True):
        render_section_header(
            "Before vs. After Response Forensics",
            "Compare any two runs on the exact same prompts to see how AI rewrote its answers — and which cited websites changed",
        )
        c1, c2 = st.columns(2)
        with c1:
            date_a = st.selectbox("Earlier Run (Before):", dates[:-1], index=max(0, len(dates) - 2), key="df_a")
        with c2:
            later = [d for d in dates if d > date_a] or dates
            date_b = st.selectbox("Later Run (After):", later, index=len(later) - 1, key="df_b")

        diff_res = compute_forensic_run_diff(filtered_all_dates, date_a, date_b, fair_l4l=fair_l4l)
        meta = diff_res["meta"]
        if meta["l4l_rows"] == 0:
            st.warning(f"No overlapping prompts found between {date_a} and {date_b} under current filters.")
            return diff_res

        st.caption(
            f"**Apples-to-Apples Mode {'ON' if fair_l4l else 'OFF'}:** Comparing **{meta['common_prompts']:,} common prompts** "
            f"({meta['l4l_rows']:,} matched rows; {meta['dropped_rows']:,} non-overlapping rows excluded)."
        )

        if not diff_res["model_switches"].empty:
            sw = ", ".join(f"**{r['AI Platform']}** (`{r['Previous Model']}` → `{r['New Model']}`)" for _, r in diff_res["model_switches"].iterrows())
            st.info(f"**Model Upgrades Detected Between Runs:** {sw}")

        st.markdown("##### How AI Platform Behavior & Answer Style Changed")
        st.dataframe(diff_res["platform_behavior_shift"], width="stretch", hide_index=True)

    st.write("")

    paired = diff_res["paired_diffs"]
    if paired.empty:
        return diff_res

    with st.container(border=True):
        render_section_header(
            "Side-by-Side Answer & Cited Website Diff Viewer",
            "When visibility or rank moves, check 'Domains Dropped' vs. 'New Domains Cited' to see what triggered the shift",
        )
        f1, f2, f3 = st.columns(3)
        with f1:
            sh_opts = ["All Changed Answers"] + sorted([s for s in paired["Shift_Type"].unique().tolist() if s != "Unchanged"]) + ["Unchanged"]
            sel_sh = st.selectbox("Filter by What Changed:", sh_opts, key="df_sh")
        with f2:
            p_opts = ["All Platforms"] + sorted(paired["AI Platform"].unique().tolist())
            sel_p = st.selectbox("Platform:", p_opts, key="df_p")
        with f3:
            t_opts = ["All Topics"] + sorted(paired["Topic"].unique().tolist())
            sel_t = st.selectbox("Topic:", t_opts, key="df_t")

        dv = paired.copy()
        if sel_sh == "All Changed Answers":
            dv = dv[dv["Shift_Type"] != "Unchanged"]
        else:
            dv = dv[dv["Shift_Type"] == sel_sh]
        if sel_p != "All Platforms":
            dv = dv[dv["AI Platform"] == sel_p]
        if sel_t != "All Topics":
            dv = dv[dv["Topic"] == sel_t]
        dv = dv.reset_index(drop=True)

        st.caption(f"Found **{len(dv):,}** matching prompt transitions.")
        if dv.empty:
            return diff_res

        show_cols = ["AI Platform", "Sub-topic", "Shift_Type", "first_brand_A", "first_brand_B", "Domains Dropped", "New Domains Cited", "Prompt (English)"]
        st.dataframe(dv[show_cols].head(120), width="stretch", hide_index=True)

        lbls = [f"[{r['AI Platform']} • {r['Shift_Type']}] {r['Prompt (English)'][:95]}" for _, r in dv.head(120).iterrows()]
        idx = st.selectbox("Inspect Before vs. After answer:", range(len(lbls)), format_func=lambda i: lbls[i], key="df_pick")
        row = dv.iloc[idx]

        st.markdown(f"**Prompt:** {row['Prompt (English)']}")
        st.markdown(
            f"**Sources Dropped:** `{row['Domains Dropped']}` &nbsp;|&nbsp; **New Sources Cited:** `{row['New Domains Cited']}`"
        )

        cl, cr = st.columns(2, gap="medium")
        with cl:
            st.caption(f"**BEFORE ({date_a})** • `{row['Model_A']}` • {row['outcome_A']} • Tone: {row['own_stance_A']} • {row['word_count_A']} words")
            st.markdown(highlight_forensic_html(row["clean_body_A"], brand_config, language), unsafe_allow_html=True)
        with cr:
            st.caption(f"**AFTER ({date_b})** • `{row['Model_B']}` • {row['outcome_B']} • Tone: {row['own_stance_B']} • {row['word_count_B']} words")
            st.markdown(highlight_forensic_html(row["clean_body_B"], brand_config, language), unsafe_allow_html=True)

    return diff_res
