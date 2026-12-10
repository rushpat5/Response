"""View 3: Us vs. Rivals — Simple Head-to-Head Framing & Same-Answer Quote Contrast."""
from __future__ import annotations

import html
import re
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.forensics import extract_same_prompt_us_vs_rival, highlight_forensic_html
from ui.styles import render_section, render_source_chips, render_term_notes


def render_rivals_view(
    snapshot_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    proof_mat: pd.DataFrame,
    language: str,
) -> None:
    own_brand = brand_config["own_brand"]
    rivals = [b for b, r in brand_config["role_map"].items() if r != "Own Brand"]
    if snapshot_df.empty or not rivals:
        st.info("No verified competitors found in this slice.")
        return

    # Rank competitors by shared answers with own brand
    both_df = snapshot_df[snapshot_df["own_present"]]
    ranked = sorted(
        [(rv, int(both_df["brands_found"].str.contains(re.escape(rv), case=False, na=False).sum())) for rv in rivals],
        key=lambda x: -x[1],
    )
    ranked = [x for x in ranked if x[1] > 0]
    if not ranked:
        st.info(f"No AI answers mention both {own_brand} and a competitor in this filtered selection.")
        return

    with st.container(border=True):
        render_section(
            f"Head-to-Head: How AI Presents {own_brand} vs. a Competitor",
            "Select any competitor to see how AI compares you side-by-side inside the exact same answers",
        )
        c1, c2 = st.columns([1.4, 1])
        with c1:
            sel_rival = st.selectbox(
                "Competitor:",
                [r for r, _ in ranked],
                format_func=lambda r: f"{r}  ({dict(ranked)[r]} shared answers)",
                key="rv_sel",
            )
        with c2:
            scope = st.radio("Answers:", ["Generic Only", "All Shared"], horizontal=True, index=0, key="rv_sc")

        work = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"] if scope == "Generic Only" else snapshot_df
        pairs = extract_same_prompt_us_vs_rival(work, brand_config, sel_rival, max_pairs=80)
        if pairs.empty:
            st.info(f"No generic shared answers between {own_brand} and {sel_rival}. Switch to 'All Shared'.")
            return

        n_sh = len(pairs)
        we_first = int((pairs["Named First"] == own_brand).sum())
        we_pct = round(we_first / n_sh * 100, 1)
        riv_pct = round(100 - we_pct, 1)

        # Clean Split Visual Bar (Who AI Names First)
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;font-size:0.84rem;font-weight:700;margin-top:8px;">'
            f'<span style="color:#2563EB;">{html.escape(own_brand)} Named First: {we_pct:.0f}% ({we_first})</span>'
            f'<span style="color:#D97706;">{html.escape(sel_rival)} Named First: {riv_pct:.0f}% ({n_sh - we_first})</span>'
            f'</div>'
            f'<div class="split-bar">'
            f'<div class="split-own" style="width:{we_pct}%;"></div>'
            f'<div class="split-rival" style="width:{riv_pct}%;"></div>'
            f'</div>'
            f'<div style="font-size:0.74rem;color:#6B7280;margin-bottom:6px;">Based on n={n_sh} shared answers. Note: Single-run ordering fluctuates in LLMs — focus on the claims and phrasing below.</div>',
            unsafe_allow_html=True,
        )

        # Top 3 Proof Points Comparison (Us vs Rival)
        if not proof_mat.empty and own_brand in proof_mat["Brand"].values and sel_rival in proof_mat["Brand"].values:
            pp_cols = [c for c in proof_mat.columns if c not in ("Brand", "Role", "Sentences")]
            r_own = proof_mat[proof_mat["Brand"] == own_brand].iloc[0]
            r_riv = proof_mat[proof_mat["Brand"] == sel_rival].iloc[0]
            top_own = [f"{c} ({float(r_own[c]):.0f}%)" for c in sorted(pp_cols, key=lambda x: -float(r_own[x]))[:3] if float(r_own[c]) > 0]
            top_riv = [f"{c} ({float(r_riv[c]):.0f}%)" for c in sorted(pp_cols, key=lambda x: -float(r_riv[x]))[:3] if float(r_riv[c]) > 0]

            p1, p2 = st.columns(2, gap="medium")
            with p1:
                chips = "".join(f'<span class="pill-blue" style="margin:3px 5px 3px 0;">{html.escape(x)}</span>' for x in top_own) or '<span style="color:#9CA3AF;">General mentions</span>'
                st.markdown(f'<div style="margin-top:10px;"><div style="font-size:0.74rem;font-weight:700;color:#6B7280;text-transform:uppercase;margin-bottom:4px;">Top Claims AI Makes About {html.escape(own_brand)}</div>{chips}</div>', unsafe_allow_html=True)
            with p2:
                chips = "".join(f'<span class="pill-amber" style="margin:3px 5px 3px 0;">{html.escape(x)}</span>' for x in top_riv) or '<span style="color:#9CA3AF;">General mentions</span>'
                st.markdown(f'<div style="margin-top:10px;"><div style="font-size:0.74rem;font-weight:700;color:#6B7280;text-transform:uppercase;margin-bottom:4px;">Top Claims AI Makes About {html.escape(sel_rival)}</div>{chips}</div>', unsafe_allow_html=True)

    st.write("")

    # Magazine-Style Side-by-Side Excerpts
    ord_f = st.selectbox(
        "Show shared answers:",
        [f"Where {sel_rival} Was Named BEFORE {own_brand}", "All Shared Answers", f"Where {own_brand} Was Named First"],
        index=0 if (pairs["Named First"] == sel_rival).any() else 1,
        key="rv_ord",
    )
    view = pairs.copy()
    if ord_f.startswith(f"Where {sel_rival}"):
        view = view[view["Named First"] == sel_rival]
    elif ord_f.startswith(f"Where {own_brand}"):
        view = view[view["Named First"] == own_brand]
    view = view.reset_index(drop=True)

    own_col = f"What AI Said About {own_brand}"
    riv_col = f"What AI Said About {sel_rival}"

    def _clean_md_excerpt(t: str) -> str:
        s = html.escape(t)
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        return s.replace("\n", "<br><br>")

    st.caption(f"Showing top 8 of {len(view)} side-by-side contrasts:")
    for _, r in view.head(8).iterrows():
        with st.container(border=True):
            pcls = "pill-green" if r["Named First"] == own_brand else "pill-amber"
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">'
                f'<span style="font-weight:700;font-size:0.95rem;color:#111827;">{html.escape(r["Prompt (English)"])}</span>'
                f'<span class="{pcls}">First: {html.escape(r["Named First"])} • {html.escape(r["AI Platform"])}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            cl, cr = st.columns(2, gap="medium")
            with cl:
                st.markdown(
                    f'<div class="vs-panel vs-panel-own">'
                    f'<div style="font-size:0.73rem;font-weight:800;color:#2563EB;text-transform:uppercase;margin-bottom:8px;">{html.escape(own_brand)}</div>'
                    f'<div style="font-size:0.86rem;color:#1F2937;line-height:1.6;">{_clean_md_excerpt(r[own_col])}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with cr:
                st.markdown(
                    f'<div class="vs-panel vs-panel-rival">'
                    f'<div style="font-size:0.73rem;font-weight:800;color:#D97706;text-transform:uppercase;margin-bottom:8px;">{html.escape(sel_rival)}</div>'
                    f'<div style="font-size:0.86rem;color:#1F2937;line-height:1.6;">{_clean_md_excerpt(r[riv_col])}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with st.expander("Read full answer & sources"):
                st.markdown(render_source_chips(r["cited_domains"]), unsafe_allow_html=True)
                st.markdown(highlight_forensic_html(r["full_body"], brand_config, language), unsafe_allow_html=True)

    render_term_notes("us_vs_rivals", "Notes: How to read Shared Answers, Split Bars & Highlights")
