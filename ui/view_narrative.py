"""View 2: What AI Says — Proof Points, Ghost Citations (Kevin Indig / Semrush), AI Pushback & Ranges."""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from core.forensics import build_ghost_citation_audit, build_proof_point_audit, highlight_forensic_html
from ui.styles import PLOTLY_CONFIG, render_editorial_table, render_section, render_source_chips, render_stat_card, render_term_notes, style_plotly


def render_narrative_view(
    snapshot_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    sub_lines: List[str],
    language: str,
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    own_brand = brand_config["own_brand"]
    if snapshot_df.empty:
        st.info("No answers match the current filters.")
        return pd.DataFrame(), pd.DataFrame(), {}

    proof_mat, ev_quotes = build_proof_point_audit(snapshot_df, brand_config, language=language, top_n_brands=8)
    nb_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"].copy()
    ghost_res = build_ghost_citation_audit(nb_df)

    # 1. Kevin Indig / Semrush Mention vs. Citation Quadrant (Ghost Citations Audit on Non-Branded!)
    if not nb_df.empty and ghost_res["counts"]:
        cnts = ghost_res["counts"]
        n_gold = int(cnts.get("Named + Site Cited (Gold)", 0))
        n_ghost = int(cnts.get("Ghost Citation (Site Cited, Not Named)", 0))
        n_3pp = int(cnts.get("Named Only (3PP-Driven)", 0))

        with st.container(border=True):
            render_section(
                f"Mentions vs. Citations: Ghost Citations Audit (Generic Questions, n={len(nb_df):,})",
                f"Separates answers where AI reads our website without naming {own_brand} ('Ghost Citations') vs. answers where AI names us via 3rd-party sites",
            )
            g1, g2, g3 = st.columns(3, gap="small")
            with g1:
                render_stat_card("Gold (Named + Site Cited)", f"{n_gold:,}", "Best", "green", f"AI names {own_brand} AND links to our website", tooltip="Best possible visibility: AI names our brand in the answer AND cites B.com as a source link.")
            with g2:
                render_stat_card("Ghost Citations", f"{n_ghost:,}", "Missed Credit", "amber" if n_ghost > 0 else "green", f"AI cites our site as a source, but NEVER names {own_brand}", tooltip="AI read and cited our website as a source, but left our brand name out of the answer text. Fix by tying brand name clearly into B.com guide takeaways.")
            with g3:
                render_stat_card("Named Only (3PP-Driven)", f"{n_3pp:,}", "3rd-Party", "blue", f"AI names {own_brand} using external sites, no B.com link", tooltip="AI named our brand based on external 3rd-party websites (reviews, blogs, retailers) without citing our own B.com site.")

            st.write("")
            bp = ghost_res["by_platform"]
            if not bp.empty:
                t_rows = []
                for _, r in bp.iterrows():
                    gold_v = int(r.get("Named + Site Cited (Gold)", 0))
                    ghost_v = int(r.get("Ghost Citation (Site Cited, Not Named)", 0))
                    tpp_v = int(r.get("Named Only (3PP-Driven)", 0))
                    t_rows.append([
                        f'<strong>{html.escape(str(r["AI Platform"]))}</strong>',
                        f'<span class="pill-green">{gold_v}</span>',
                        f'<span class="pill-amber">{ghost_v}</span>' if ghost_v > 0 else '<span style="color:#9CA3AF;">0</span>',
                        f'<span class="pill-blue">{tpp_v}</span>',
                    ])
                render_editorial_table(
                    ["AI Platform", "Gold (Named + Cited)", "Ghost Citations (Cited Only)", "3PP-Driven (Named Only)"],
                    t_rows,
                )

            ghost_rows = ghost_res["ghost_rows"]
            if not ghost_rows.empty:
                with st.expander(f"Inspect {len(ghost_rows)} Ghost Citation answers (where AI used our site but left {own_brand} unnamed)"):
                    glbls = [f"[{r['AI Platform']} • {r['Sub-topic']}] {r['Prompt (English)'][:95]}" for _, r in ghost_rows.head(60).iterrows()]
                    gpk = st.selectbox("Open a Ghost Citation answer:", range(len(glbls)), format_func=lambda i: glbls[i], key="gh_pk")
                    grec = ghost_rows.iloc[gpk]
                    st.markdown(render_source_chips(grec["cited_domains"], "Cited domains (includes our site):"), unsafe_allow_html=True)
                    st.markdown(highlight_forensic_html(grec["clean_body"], brand_config, language), unsafe_allow_html=True)

        st.write("")

    # 2. Clean Horizontal Bar Chart: What Concrete Proof Points AI Repeats About OUR Brand
    with st.container(border=True):
        render_section(
            f"What Concrete Claims AI Repeats About {own_brand}",
            "Share of sentences mentioning our brand that include each verifiable proof point or friction point",
        )
        if proof_mat.empty or own_brand not in proof_mat["Brand"].values:
            st.info(f"Not enough {own_brand} sentences in this selection.")
        else:
            pp_cols = [c for c in proof_mat.columns if c not in ("Brand", "Role", "Sentences")]
            own_row = proof_mat[proof_mat["Brand"] == own_brand].iloc[0]
            own_sents_n = int(own_row["Sentences"])
            st.caption(f"Based on **n={own_sents_n:,}** sentences mentioning {own_brand}.")
            bars = pd.DataFrame([{"Claim": c, "Pct": float(own_row[c])} for c in pp_cols])
            bars = bars[bars["Pct"] > 0].sort_values("Pct", ascending=False)

            if not bars.empty:
                colors = [
                    "#E11D48" if ("Contains Lotion" in c or "Price Friction" in c) else "#2563EB"
                    for c in bars["Claim"]
                ]
                fig = px.bar(bars, x="Pct", y="Claim", orientation="h", text="Pct")
                fig.update_traces(marker_color=colors, texttemplate="%{text:.1f}%", textposition="outside", width=0.58)
                fig = style_plotly(fig, height=max(260, 34 * len(bars)))
                fig.update_xaxes(range=[0, max(bars["Pct"].max() * 1.25, 12)], title="")
                fig.update_yaxes(title="", autorange="reversed")
                st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

            st.markdown("##### Read Verbatim Quotes Behind Any Claim")
            pick_c = st.selectbox("Choose a claim:", bars["Claim"].tolist() if not bars.empty else pp_cols, key="nar_claim")
            quotes = ev_quotes.get((own_brand, pick_c), [])
            if not quotes:
                st.caption("No verbatim quotes matched for this claim.")
            else:
                for q in quotes[:5]:
                    st.markdown(
                        f'<div class="quote-card">'
                        f'<div class="quote-meta">{html.escape(q["Platform"])} • {html.escape(q["Topic"])} — <em>{html.escape(q["Prompt"][:100])}</em></div>'
                        f'<div class="quote-txt">“{html.escape(q["Quote"])}”</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    st.write("")

    # 3. Where AI Pushes Back on Our Claims (Branded Skepticism Audit)
    push_export = pd.DataFrame()
    with st.container(border=True):
        render_section(
            f"Where AI Pushes Back on {own_brand} Claims (Branded Questions)",
            "Answers where Claude, ChatGPT, or Perplexity say 'no independent proof' or 'cannot confirm' — signals missing 3rd-party corroboration",
        )
        br_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Branded"]
        sk_hits = br_df[br_df["has_skepticism"]].copy().reset_index(drop=True)

        if br_df.empty:
            st.info("No Branded questions in this selection.")
        elif sk_hits.empty:
            st.success(f"No AI skepticism or pushback detected on Branded {own_brand} questions (n={len(br_df):,}).")
        else:
            push_export = sk_hits[["Date_str", "AI Platform", "Topic", "Sub-topic", "Prompt (English)", "skepticism_snippet"]].rename(
                columns={"skepticism_snippet": "AI Pushback Quote"}
            )
            p_counts = sk_hits["AI Platform"].value_counts()
            pills = "".join(f'<span class="pill-rose" style="margin-right:6px;">{html.escape(p)}: {c} answers</span>' for p, c in p_counts.items())
            st.markdown(f'<div style="margin-bottom:12px;">{pills}</div>', unsafe_allow_html=True)

            for _, r in sk_hits.head(5).iterrows():
                st.markdown(
                    f'<div class="quote-card quote-card-rose">'
                    f'<div class="quote-meta">{html.escape(r["AI Platform"])} • {html.escape(r["Sub-topic"])} — <strong>{html.escape(r["Prompt (English)"])}</strong></div>'
                    f'<div class="quote-txt">“{html.escape(r["skepticism_snippet"])}”</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            with st.expander(f"Inspect full AI answer for any of the {len(sk_hits)} pushback responses"):
                lbls = [f"[{r['AI Platform']} • {r['Sub-topic']}] {r['Prompt (English)'][:95]}" for _, r in sk_hits.head(80).iterrows()]
                pk = st.selectbox("Select question:", range(len(lbls)), format_func=lambda i: lbls[i], key="nar_sk")
                st.markdown(highlight_forensic_html(sk_hits.iloc[pk]["clean_body"], brand_config, language), unsafe_allow_html=True)

    st.write("")

    # 4. Product Ranges AI Mentions Most
    pres = snapshot_df[snapshot_df["own_present"]]
    sl_rows = []
    if not pres.empty and sub_lines:
        for sl in sub_lines:
            pat = re.compile(r"(?<!\w)" + re.escape(sl) + r"(?!\w)", re.I)
            m = pres["clean_body"].str.contains(pat, na=False)
            if m.sum() > 0:
                sl_rows.append((sl, int(m.sum()), round(m.mean() * 100, 1), pres.loc[m, "Topic"].value_counts().index[0]))
    if sl_rows:
        sl_rows.sort(key=lambda x: -x[1])
        with st.container(border=True):
            render_section(f"Which {own_brand} Ranges AI Mentions Most", f"Share of our brand answers (n={len(pres):,}) naming each product line")
            tbl_rows = []
            for sl, cnt, pct, top_t in sl_rows[:8]:
                bar = f'<div class="bar-cell"><div class="bar-track"><div class="bar-fill-blue" style="width:{min(pct,100):.0f}%;"></div></div><span class="bar-val">{pct:.0f}%</span></div>'
                tbl_rows.append([f'<strong>{html.escape(sl)}</strong>', bar, f'{cnt:,}', f'<span class="pill-slate">{html.escape(top_t.split(". ", 1)[-1])}</span>'])
            render_editorial_table(["Product Range", "% of Our Answers", "Answers", "Main Topic"], tbl_rows)

    render_term_notes("what_ai_says", "Notes: What do Ghost Citations, Proof Points & AI Pushback mean?")
    return proof_mat, push_export, ghost_res
