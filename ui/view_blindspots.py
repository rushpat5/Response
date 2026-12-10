"""View 1: Where We Lose — Blind-Spot Table, Multi-Run Volatility Filter (SparkToro) & Side-by-Side Reader."""
from __future__ import annotations

import html
import re
from typing import Any, Dict

import pandas as pd
import streamlit as st

from core.forensics import (
    build_multirun_stability,
    build_prompt_action_queue,
    build_subtopic_battleground,
    highlight_forensic_html,
)
from ui.styles import render_editorial_table, render_section, render_source_chips, render_stat_card, render_term_notes


def _clean_label(s: str) -> str:
    return re.sub(r"^\d+\.\s*", "", str(s)).strip()


def render_blindspots_view(
    snapshot_df: pd.DataFrame,
    all_dates_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str,
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    own_brand = brand_config["own_brand"]
    nb_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"].copy()
    if nb_df.empty:
        st.info("No generic (Non-Branded) questions found for the current filters.")
        return pd.DataFrame(), pd.DataFrame(), {"enabled": False}

    battle_df = build_subtopic_battleground(nb_df)
    queue_df = build_prompt_action_queue(nb_df)

    all_nb = all_dates_df[all_dates_df["Branded / Non-Branded"] == "Non-Branded"].copy()
    stab_res = build_multirun_stability(all_nb, max_recent_runs=5, min_runs_required=3)

    # 1. Three Clean Diagnostic Numbers (with transparent n= sample sizes)
    n = len(nb_df)
    shutouts = int((nb_df["outcome"] == "Shutout (Competitors Only)").sum())
    behind = int((nb_df["outcome"] == "Contested — Behind Competitor").sum())
    edu = int((nb_df["outcome"] == "Educational Only (0 Brands)").sum())

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        render_stat_card("Competitor Shutouts", f"{shutouts:,}", f"{shutouts/n*100:.1f}%", "rose", f"Out of n={n:,} generic answers — rivals named, zero {own_brand}", tooltip="Generic AI answers where at least one competitor was named and our brand did not appear at all.")
    with c2:
        render_stat_card("Ranked Behind a Rival", f"{behind:,}", f"{behind/n*100:.1f}%", "amber", f"{own_brand} appears, but a competitor is named earlier", tooltip="Our brand is mentioned in the answer, but a competitor is introduced before us (Position #1).")
    with c3:
        render_stat_card("Advice Only (0 Brands)", f"{edu:,}", f"{edu/n*100:.1f}%", "blue", "Pure parenting tips where AI didn't name any brand", tooltip="Informational parenting answers with zero brands named. Win these via B.com parenting guides cited as sources.")

    st.write("")

    # 2. Multi-Run Consistency Check (SparkToro / Rand Fishkin Methodology — separates real losses from LLM randomness!)
    if stab_res["enabled"]:
        pairs = stab_res["pairs"]
        n_pairs = len(pairs)
        n_struct = int((pairs["Stability"] == "Structural Competitor Loss (0–19%)").sum())
        n_vol = int((pairs["Stability"] == "Volatile / Coin-Flip (20–79%)").sum())
        n_solid = int((pairs["Stability"] == "Rock-Solid Win (80–100%)").sum())
        runs_str = f"{stab_res['runs_used'][0]} → {stab_res['runs_used'][-1]} ({len(stab_res['runs_used'])} runs)"

        with st.container(border=True):
            render_section(
                "Signal vs. Noise: Multi-Run Consistency Check",
                f"Checked across {len(stab_res['runs_used'])} runs ({runs_str}, n={n_pairs:,} prompt × platform pairs). AI answers fluctuate run-to-run — focus fixes on Structural Losses, not Coin-Flips.",
            )
            sc1, sc2, sc3 = st.columns(3, gap="small")
            with sc1:
                render_stat_card("Structural Competitor Losses", f"{n_struct:,}", f"{n_struct/n_pairs*100:.1f}%", "rose", "Rivals beat us consistently across runs (fix first)", tooltip="Appeared in 0-19% of recent runs while competitors consistently won. Real persistent blind spots, not random AI noise.")
            with sc2:
                render_stat_card("Volatile / Coin-Flip", f"{n_vol:,}", f"{n_vol/n_pairs*100:.1f}%", "amber", "Appears in 20–79% of runs (normal LLM randomness)", tooltip="Brand appears in 20-79% of runs. Normal probabilistic LLM variation — avoid overreacting to a single-run swing.")
            with sc3:
                render_stat_card("Rock-Solid Wins", f"{n_solid:,}", f"{n_solid/n_pairs*100:.1f}%", "green", f"{own_brand} appears in 80–100% of runs", tooltip="Brand appears consistently in 80-100% of recent runs for that prompt and AI platform.")

            with st.expander("See Multi-Run Volatility % by AI Platform"):
                ps = stab_res["summary"]
                p_rows = []
                for _, r in ps.iterrows():
                    s_loss = float(r.get("Structural Competitor Loss (0–19%)", 0.0))
                    s_vol = float(r.get("Volatile / Coin-Flip (20–79%)", 0.0))
                    s_win = float(r.get("Rock-Solid Win (80–100%)", 0.0))
                    p_rows.append([
                        f'<strong>{html.escape(str(r["AI Platform"]))}</strong>',
                        f'<span class="pill-rose">{s_loss:.1f}%</span>',
                        f'<span class="pill-amber">{s_vol:.1f}%</span>',
                        f'<span class="pill-green">{s_win:.1f}%</span>',
                    ])
                render_editorial_table(
                    ["AI Platform", "Structural Loss %", "Volatile / Coin-Flip %", "Rock-Solid Win %"],
                    p_rows,
                )

        st.write("")

    # 3. Crisp Editorial Blind-Spot Table (with sample-size warning for tiny sub-topics!)
    with st.container(border=True):
        render_section(
            "Top Blind Spots by Sub-Topic (Current Run)",
            f"Exact sub-topics where competitors shut out {own_brand} on generic questions",
        )
        active_bleed = battle_df[battle_df["Shutout % (0 Us, Rivals Win)"] > 0].head(12)
        if active_bleed.empty:
            st.success(f"Zero competitor shutouts in this filtered view — {own_brand} appears whenever rivals do.")
        else:
            rows_html = []
            for _, r in active_bleed.iterrows():
                pct = float(r["Shutout % (0 Us, Rivals Win)"])
                cnt_n = int(r["Answers"])
                bar = (
                    f'<div class="bar-cell">'
                    f'<div class="bar-track"><div class="bar-fill-rose" style="width:{min(pct, 100):.0f}%;"></div></div>'
                    f'<span class="bar-val">{pct:.0f}%</span>'
                    f'</div>'
                )
                rivals_raw = str(r["Top Rivals Beating Us"])
                r_pills = "".join(f'<span class="pill-slate">{html.escape(x.strip())}</span>' for x in rivals_raw.split(",")[:3]) if rivals_raw and rivals_raw != "—" else '<span style="color:#9CA3AF;">—</span>'
                sub_cell = (
                    f'<div style="font-weight:700;color:#111827;">{html.escape(_clean_label(r["Sub-topic"]))}</div>'
                    f'<div style="font-size:0.75rem;color:#6B7280;">{html.escape(_clean_label(r["Topic"]))}</div>'
                )
                n_badge = f'<span style="color:#4B5563;font-weight:600;">n={cnt_n}</span>' + (' <span class="pill-amber" title="Small sample size — interpret carefully">low n</span>' if cnt_n < 15 else "")
                rows_html.append([sub_cell, bar, r_pills, n_badge])

            render_editorial_table(
                ["Sub-Topic", "Competitor Shutout Rate", "Who AI Recommends Instead", "Sample"],
                rows_html,
            )

    st.write("")

    # 4. Clean Side-by-Side Answer Reader (includes Structural Loss filter when multi-run data exists!)
    with st.container(border=True):
        render_section(
            "Read Actual Answers: Why One AI Picks Us and Another Picks a Rival",
            "Compare Winning vs. Losing platforms side-by-side along with the exact websites each platform relied on",
        )
        if queue_df.empty:
            return battle_df, queue_df, stab_res

        focus_opts = ["Split Questions (We Win Some, Lose Others)", "Total Shutouts (0 Platforms Mention Us)"]
        if stab_res["enabled"]:
            struct_keys = set(stab_res["pairs"].loc[stab_res["pairs"]["Stability"] == "Structural Competitor Loss (0–19%)", "Prompt_Key"])
            if struct_keys:
                focus_opts.insert(0, "Proven Multi-Run Structural Losses (Highest Priority)")
        focus_opts.append("All Generic Questions")

        cf1, cf2 = st.columns([1.2, 1])
        with cf1:
            focus_mode = st.selectbox("Question list:", focus_opts, index=0, key="bs_mode")
        with cf2:
            sub_opts = ["All Sub-Topics"] + sorted(queue_df["Sub-topic"].unique().tolist())
            sub_pick = st.selectbox("Sub-Topic:", sub_opts, key="bs_sub")

        qview = queue_df.copy()
        if focus_mode.startswith("Proven Multi-Run") and stab_res["enabled"]:
            struct_keys = set(stab_res["pairs"].loc[stab_res["pairs"]["Stability"] == "Structural Competitor Loss (0–19%)", "Prompt_Key"])
            qview = qview[qview["Prompt_Key"].isin(struct_keys)]
        elif focus_mode.startswith("Split"):
            qview = qview[qview["Bucket"] == "Winnable Split (Platform Gap)"]
        elif focus_mode.startswith("Total Shutouts"):
            qview = qview[qview["Bucket"] == "Total Shutout (0 Platforms)"]
        if sub_pick != "All Sub-Topics":
            qview = qview[qview["Sub-topic"] == sub_pick]
        qview = qview.reset_index(drop=True)

        if qview.empty:
            st.info("No questions in this bucket for the selected Sub-Topic. Try 'All Generic Questions'.")
            return battle_df, queue_df, stab_res

        q_labels = [
            f"[{r['Our Platforms']} • {_clean_label(r['Sub-topic'])}] {r['Prompt (English)'][:100]}"
            for _, r in qview.head(80).iterrows()
        ]
        sel_i = st.selectbox("Choose a question to inspect:", range(len(q_labels)), format_func=lambda i: q_labels[i], key="bs_q")
        qrow = qview.iloc[sel_i]
        p_rows = nb_df[nb_df["Prompt_Key"] == qrow["Prompt_Key"]].drop_duplicates(subset=["AI Platform"]).reset_index(drop=True)

        st.markdown(
            f'<div style="background:#F9FAFB;border:1px solid #E5E7EB;border-radius:10px;padding:12px 16px;margin:8px 0 14px 0;">'
            f'<div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;color:#6B7280;margin-bottom:3px;">Question Asked • {_clean_label(qrow["Sub-topic"])} • Mentioned on {qrow["Our Platforms"]} Platforms</div>'
            f'<div style="font-size:0.98rem;font-weight:700;color:#111827;">{html.escape(qrow["Prompt (English)"])}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        plats = p_rows["AI Platform"].tolist()
        if len(plats) >= 2:
            wins = p_rows.loc[p_rows["own_present"], "AI Platform"].tolist()
            losses = p_rows.loc[~p_rows["own_present"], "AI Platform"].tolist()
            def_l = plats.index(wins[0]) if wins else 0
            def_r = plats.index(losses[0]) if losses else min(1, len(plats) - 1)

            cl, cr = st.columns(2, gap="medium")
            for col_obj, side_lbl, def_idx, skey in [
                (cl, "Left AI Platform", def_l, "bs_pl"),
                (cr, "Right AI Platform", def_r, "bs_pr"),
            ]:
                with col_obj:
                    p_sel = st.selectbox(side_lbl, plats, index=def_idx, key=skey)
                    rec = p_rows[p_rows["AI Platform"] == p_sel].iloc[0]
                    oc = rec["outcome"]
                    pcls = "pill-green" if "Exclusive" in oc or "#1" in oc else ("pill-rose" if "Shutout" in oc else ("pill-amber" if "Behind" in oc else "pill-blue"))
                    ldr = rec["first_brand"] or "No brand named"
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:8px;margin:4px 0 2px 0;flex-wrap:wrap;">'
                        f'<span class="{pcls}">{html.escape(oc)}</span>'
                        f'<span style="font-size:0.78rem;color:#6B7280;">First named: <strong style="color:#111827;">{html.escape(ldr)}</strong></span>'
                        f'</div>'
                        + render_source_chips(rec["cited_domains"]),
                        unsafe_allow_html=True,
                    )
                    st.markdown(highlight_forensic_html(rec["clean_body"], brand_config, language), unsafe_allow_html=True)
        elif len(plats) == 1:
            rec = p_rows.iloc[0]
            st.markdown(render_source_chips(rec["cited_domains"]), unsafe_allow_html=True)
            st.markdown(highlight_forensic_html(rec["clean_body"], brand_config, language), unsafe_allow_html=True)

    render_term_notes("where_we_lose", "Notes: What do Shutouts, Structural Losses, Coin-Flips & low n mean?")
    return battle_df, queue_df, stab_res
