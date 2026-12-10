"""Tab 3: Us vs. Competitor Framing — Side-by-Side Exact Quotes Inside the SAME AI Answer."""
from __future__ import annotations

import html
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.forensics import extract_same_prompt_us_vs_rival, highlight_forensic_html
from ui.styles import render_kpi_card, render_section_header


def render_contrast_tab(
    snapshot_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str,
) -> None:
    own_brand = brand_config["own_brand"]
    rivals = [b for b, r in brand_config["role_map"].items() if r != "Own Brand"]

    if snapshot_df.empty or not rivals:
        st.info("No competitors found in this slice. Check Tab 5 to verify tracked brands.")
        return

    with st.container(border=True):
        render_section_header(
            f"Same-Answer Contrast: How AI Describes {own_brand} vs. a Competitor Side-by-Side",
            "Finds AI answers where BOTH brands appear together and pulls out the exact lines written for each brand — ready for QBR slides",
        )

        # Rank rivals by co-occurrence with own_brand
        both_df = snapshot_df[snapshot_df["own_present"]]
        rival_counts = sorted(
            [(rv, int(both_df["brands_found"].str.contains(rv, case=False, na=False).sum())) for rv in rivals],
            key=lambda x: -x[1],
        )
        rival_counts = [x for x in rival_counts if x[1] > 0]
        if not rival_counts:
            st.info(f"No answers contain both {own_brand} and a competitor in this filtered selection.")
            return

        c_sel1, c_sel2 = st.columns([1.3, 1])
        with c_sel1:
            sel_rival = st.selectbox(
                "Pick competitor to compare head-to-head:",
                [r for r, _ in rival_counts],
                format_func=lambda r: f"{r} ({dict(rival_counts)[r]} shared answers)",
                key="con_rival",
            )
        with c_sel2:
            bnb_opt = st.radio("Scope:", ["All Shared Answers", "Non-Branded Only", "Branded Only"], horizontal=True, index=1, key="con_bnb")

        work = snapshot_df
        if bnb_opt == "Non-Branded Only":
            work = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"]
        elif bnb_opt == "Branded Only":
            work = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Branded"]

        pairs_df = extract_same_prompt_us_vs_rival(work, brand_config, sel_rival, max_pairs=100)
        if pairs_df.empty:
            st.info(f"No shared answers between {own_brand} and {sel_rival} in that scope. Try 'All Shared Answers'.")
            return

        n_sh = len(pairs_df)
        we_first = int((pairs_df["Named First"] == own_brand).sum())
        riv_first = n_sh - we_first

        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            render_kpi_card("Shared Answers Found", f"{n_sh}", "Head-to-Head", "blue", f"Both {own_brand} & {sel_rival} appear")
        with k2:
            render_kpi_card(f"{own_brand} Named First", f"{we_first}", f"{we_first/n_sh*100:.0f}%", "green", "Positioned ahead of rival")
        with k3:
            render_kpi_card(f"{sel_rival} Named First", f"{riv_first}", f"{riv_first/n_sh*100:.0f}%", "amber" if riv_first > 0 else "green", "Rival positioned ahead of us")

    st.write("")

    # Show crisp side-by-side quote cards (QBR slide ready!)
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        order_filter = st.selectbox(
            "Filter shared answers by who was named first:",
            ["All Shared Answers", f"Where {sel_rival} Was Named BEFORE {own_brand}", f"Where {own_brand} Was Named First"],
            key="con_ord",
        )
    with col_f2:
        t_opts = ["All Topics"] + sorted(pairs_df["Topic"].unique().tolist())
        t_pick = st.selectbox("Filter by Topic:", t_opts, key="con_top")

    view = pairs_df.copy()
    if order_filter.startswith(f"Where {sel_rival}"):
        view = view[view["Named First"] == sel_rival]
    elif order_filter.startswith(f"Where {own_brand}"):
        view = view[view["Named First"] == own_brand]
    if t_pick != "All Topics":
        view = view[view["Topic"] == t_pick]
    view = view.reset_index(drop=True)

    st.caption(f"Showing top 10 of **{len(view)}** side-by-side framing contrasts:")
    own_col = f"What AI Said About {own_brand}"
    riv_col = f"What AI Said About {sel_rival}"

    for idx, r in view.head(10).iterrows():
        with st.container(border=True):
            badge_cls = "pill-green" if r["Named First"] == own_brand else "pill-amber"
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px;flex-wrap:wrap;">'
                f'<span style="font-weight:700;color:#0F172A;font-size:0.95rem;">{html.escape(r["Prompt (English)"])}</span>'
                f'<span class="{badge_cls}">Named First: {html.escape(r["Named First"])} • {html.escape(r["AI Platform"])} • {html.escape(r["Sub-topic"])}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            cl, cr = st.columns(2, gap="medium")
            with cl:
                st.markdown(
                    f'<div class="match-card match-card-own">'
                    f'<div style="font-size:0.75rem;font-weight:800;color:#2563EB;text-transform:uppercase;margin-bottom:6px;">What AI Said About {html.escape(own_brand)}</div>'
                    f'<div style="font-size:0.86rem;color:#1E293B;line-height:1.58;">{html.escape(r[own_col]).replace(chr(10), "<br><br>")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with cr:
                st.markdown(
                    f'<div class="match-card match-card-rival">'
                    f'<div style="font-size:0.75rem;font-weight:800;color:#D97706;text-transform:uppercase;margin-bottom:6px;">What AI Said About {html.escape(sel_rival)}</div>'
                    f'<div style="font-size:0.86rem;color:#1E293B;line-height:1.58;">{html.escape(r[riv_col]).replace(chr(10), "<br><br>")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with st.expander("Open full response & cited websites"):
                doms = r["cited_domains"].replace("|", ", ") or "No links cited"
                st.caption(f"**Websites cited in this answer:** `{doms}`")
                st.markdown(highlight_forensic_html(r["full_body"], brand_config, language), unsafe_allow_html=True)
