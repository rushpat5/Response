"""Tab 2: Claims, Proof Points & AI Pushback — What LLMs Actually Repeat & Challenge."""
from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from core.forensics import build_proof_point_audit, highlight_forensic_html
from ui.charts import style_figure
from ui.styles import PLOTLY_CONFIG, render_section_header


def render_claims_tab(
    snapshot_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    sub_lines: List[str],
    language: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    own_brand = brand_config["own_brand"]
    if snapshot_df.empty:
        st.info("No answers match the current filters.")
        return pd.DataFrame(), pd.DataFrame()

    # 1. Concrete Proof-Point Audit: Us vs. Top Rivals
    with st.container(border=True):
        render_section_header(
            f"Proof-Point Audit: What Concrete Evidence LLMs Repeat for {own_brand} vs. Rivals",
            "Tracks specific verifiable claims (lab tests, OEKO-TEX/Dermatest, 0% claims, lotion friction, 12h dryness, design features, price) — % of brand sentences",
        )
        scope_pp = st.radio(
            "Analyze proof points in:",
            ["All Answers", "Non-Branded Only (Pure Shopping)", "Branded Only"],
            horizontal=True,
            index=0,
            key="pp_scope",
        )
        pp_df = snapshot_df
        if scope_pp.startswith("Non-Branded"):
            pp_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"]
        elif scope_pp == "Branded Only":
            pp_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Branded"]

        proof_mat, evidence_quotes = build_proof_point_audit(pp_df, brand_config, language=language, top_n_brands=8)
        if proof_mat.empty:
            st.info("Not enough brand sentences in this selection to build the proof-point matrix.")
        else:
            pp_cols = [c for c in proof_mat.columns if c not in ("Brand", "Role", "Sentences")]
            fig_pp = px.imshow(
                proof_mat.set_index("Brand")[pp_cols],
                text_auto=".1f",
                color_continuous_scale="Blues",
                aspect="auto",
                labels=dict(x="Proof Point / Claim", y="Brand", color="% of Sentences"),
            )
            fig_pp = style_figure(fig_pp, height=max(320, 42 * len(proof_mat)))
            fig_pp.update_xaxes(tickangle=-25)
            st.plotly_chart(fig_pp, width="stretch", config=PLOTLY_CONFIG)

            # Clickable Proof-Point Quote Inspector
            st.markdown("##### Read Exact Sentences Behind Any Proof Point")
            qc1, qc2 = st.columns(2)
            with qc1:
                pick_b = st.selectbox("Brand:", proof_mat["Brand"].tolist(), key="pp_b")
            with qc2:
                pick_pp = st.selectbox("Proof Point / Claim:", pp_cols, key="pp_c")

            quotes = evidence_quotes.get((pick_b, pick_pp), [])
            if not quotes:
                st.caption(f"No sentences found for **{pick_b}** mentioning **{pick_pp}** in this slice.")
            else:
                st.caption(f"Showing up to {len(quotes)} real sentences where AI linked **{pick_b}** with **{pick_pp}**:")
                for q in quotes[:6]:
                    st.markdown(
                        f'<div class="quote-box"><strong>[{q["Platform"]} • {q["Topic"]}]</strong> <em>{q["Prompt"][:100]}</em><br>“{q["Quote"]}”</div>',
                        unsafe_allow_html=True,
                    )

    st.write("")

    # 2. AI Pushback & Skepticism Audit (Where LLMs challenge claims!)
    pushback_export = pd.DataFrame()
    with st.container(border=True):
        render_section_header(
            f"AI Pushback & Skepticism Audit (Where LLMs Challenge {own_brand} Claims)",
            "Flags answers where AI explicitly says 'no independent studies prove this', 'cannot confirm', or 'according to manufacturer claims'",
        )
        br_only = st.checkbox("Focus strictly on Branded questions (recommended for Brand Defense)", value=True, key="skep_br")
        sk_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Branded"] if br_only else snapshot_df
        sk_hits = sk_df[sk_df["has_skepticism"]].copy().reset_index(drop=True)

        if sk_df.empty:
            st.info("No rows in this scope.")
        else:
            col_s1, col_s2 = st.columns(2, gap="medium")
            with col_s1:
                plat_sk = sk_df.groupby("AI Platform")["has_skepticism"].agg(
                    Answers="size", Pushback_Count="sum", Pushback_Pct=lambda s: round(s.mean() * 100, 1)
                ).reset_index().sort_values("Pushback_Pct", ascending=False)
                fig_sk = px.bar(
                    plat_sk, x="Pushback_Pct", y="AI Platform", orientation="h",
                    text="Pushback_Pct", color_discrete_sequence=["#E11D48"],
                )
                fig_sk.update_traces(texttemplate="%{text:.1f}%", textposition="outside", width=0.55)
                fig_sk = style_figure(fig_sk, height=260)
                fig_sk.update_xaxes(range=[0, max(plat_sk["Pushback_Pct"].max() * 1.3, 15)], title="% of Answers With AI Pushback")
                fig_sk.update_yaxes(title="", autorange="reversed")
                st.plotly_chart(fig_sk, width="stretch", config=PLOTLY_CONFIG)

            with col_s2:
                sub_sk = sk_df.groupby(["Topic", "Sub-topic"])["has_skepticism"].agg(
                    Answers="size", Pushbacks="sum", Pushback_Pct=lambda s: round(s.mean() * 100, 1)
                ).reset_index()
                sub_sk = sub_sk[sub_sk["Pushbacks"] > 0].sort_values(["Pushbacks", "Pushback_Pct"], ascending=[False, False]).head(10)
                if sub_sk.empty:
                    st.success("Zero AI skepticism / pushback detected in this slice.")
                else:
                    st.markdown("**Sub-Topics Triggering Most AI Pushback**")
                    st.dataframe(sub_sk, width="stretch", hide_index=True)

            if not sk_hits.empty:
                pushback_export = sk_hits[["Date_str", "AI Platform", "Topic", "Sub-topic", "Prompt (English)", "skepticism_snippet"]].rename(
                    columns={"skepticism_snippet": "Exact AI Pushback Sentence"}
                )
                st.markdown(f"**Exact AI Pushback Quotes ({len(sk_hits):,} answers found)**")
                st.dataframe(pushback_export.head(60), width="stretch", hide_index=True)

                lbls = [f"[{r['AI Platform']} • {r['Sub-topic']}] {r['Prompt (English)'][:95]}" for _, r in sk_hits.head(80).iterrows()]
                pk = st.selectbox("Open full answer for any pushback quote:", range(len(lbls)), format_func=lambda i: lbls[i], key="sk_open")
                rec = sk_hits.iloc[pk]
                st.markdown(highlight_forensic_html(rec["clean_body"], brand_config, language), unsafe_allow_html=True)

    st.write("")

    # 3. Product Sub-Line / SKU Context Inspector
    with st.container(border=True):
        render_section_header(
            f"Product Sub-Line Framing ({own_brand} Ranges)",
            "See which specific ranges AI pushes — and read the exact sentences AI attaches to each range",
        )
        pres = snapshot_df[snapshot_df["own_present"]]
        sl_rows = []
        if not pres.empty and sub_lines:
            for sl in sub_lines:
                pat = re.compile(r"(?<!\w)" + re.escape(sl) + r"(?!\w)", re.I)
                m = pres["clean_body"].str.contains(pat, na=False)
                if m.sum() > 0:
                    top_t = pres.loc[m, "Topic"].value_counts().index[0]
                    sl_rows.append({
                        "Product Range": sl,
                        "Answers Mentioned": int(m.sum()),
                        "% of Our Answers": round(m.mean() * 100, 1),
                        "Top Topic": top_t,
                    })
        if sl_rows:
            sl_df = pd.DataFrame(sl_rows).sort_values("Answers Mentioned", ascending=False).reset_index(drop=True)
            c_sl1, c_sl2 = st.columns([1, 1.3], gap="medium")
            with c_sl1:
                st.dataframe(sl_df, width="stretch", hide_index=True)
            with c_sl2:
                pick_sl = st.selectbox("Read how AI describes a specific range:", sl_df["Product Range"].tolist(), key="sl_pick")
                sl_pat = re.compile(r"(?<!\w)" + re.escape(pick_sl) + r"(?!\w)", re.I)
                ex_quotes = []
                for _, r in pres[pres["clean_body"].str.contains(sl_pat, na=False)].head(20).iterrows():
                    for s in re.split(r"(?:\n+|(?<=[\.\!\?])\s+)", str(r["clean_body"])):
                        if sl_pat.search(s) and 35 <= len(s) <= 260:
                            ex_quotes.append((r["AI Platform"], r["Topic"], s.strip()))
                            break
                    if len(ex_quotes) >= 5:
                        break
                for plat, top, qt in ex_quotes:
                    st.markdown(f'<div class="quote-box"><strong>[{plat} • {top}]</strong> “{qt}”</div>', unsafe_allow_html=True)
        else:
            st.info(f"No specific {own_brand} sub-line names detected in this filtered slice.")

    return proof_mat, pushback_export
