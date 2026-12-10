"""View 4: Changes & Sources — Engine-Specific Source DNA, Blocker/Kingmaker Sites, Stale Citations & Diffs."""
from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from core.exporter import build_forensics_excel
from core.forensics import (
    build_engine_source_dna,
    build_kingmaker_blocker_sources,
    compute_forensic_run_diff,
    highlight_forensic_html,
)
from ui.styles import render_editorial_table, render_section, render_stat_card, render_term_notes


def render_brand_settings_drawer(discovered_df: pd.DataFrame, region_code: str) -> pd.DataFrame:
    with st.expander("Review Tracked Brands & Data Hygiene (Optional)", expanded=False):
        st.caption(
            "Only verified baby-care brands appearing in your uploaded file are auto-checked. "
            "Tick/untick any brand or save your custom list below."
        )
        c1, c2 = st.columns([2, 1])
        with c1:
            up_j = st.file_uploader("Load saved Brand JSON", type=["json"], key=f"lb_{region_code}")
        if up_j is not None:
            try:
                rec = json.loads(up_j.getvalue().decode("utf-8"))
                if isinstance(rec, list) and rec:
                    discovered_df = pd.DataFrame(rec)
            except Exception as exc:
                st.error(f"Invalid JSON: {exc}")

        edited = st.data_editor(
            discovered_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            key=f"eb_{region_code}",
            column_config={
                "Include": st.column_config.CheckboxColumn("Track", default=True),
                "Brand": st.column_config.TextColumn("Brand Name", required=True),
                "Role": st.column_config.SelectboxColumn("Type", options=["Own Brand", "Sister / Global Brand", "Competitor"], default="Competitor"),
                "Aliases (| separated)": st.column_config.TextColumn("Aliases (| separated)"),
                "Answers Found In": st.column_config.NumberColumn("Answers Found In", disabled=True),
            },
        )
        with c2:
            st.download_button(
                "Save Brand List (.json)",
                data=edited.to_json(orient="records", indent=2, force_ascii=False).encode("utf-8"),
                file_name=f"brands_{region_code}.json",
                mime="application/json",
                width="stretch",
            )
    return edited


def render_changes_sources_view(
    snapshot_df: pd.DataFrame,
    filtered_all_dates: pd.DataFrame,
    brand_config: Dict[str, Any],
    bcom_domains: List[str],
    sister_domains: List[str],
    language: str,
    region_code: str,
    fair_l4l: bool,
    battle_df: pd.DataFrame,
    queue_df: pd.DataFrame,
    stab_res: Dict[str, Any],
    proof_mat: pd.DataFrame,
    ghost_res: Dict[str, Any],
    pushback_df: pd.DataFrame,
    audit: Dict[str, Any],
) -> None:
    own_brand = brand_config["own_brand"]
    nb_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"]
    comps = [b for b, r in brand_config["role_map"].items() if r == "Competitor"]

    src = build_kingmaker_blocker_sources(nb_df, bcom_domains, sister_domains, comps, min_nb_rows=4)
    blockers = src["blockers"]
    kingmakers = src["kingmakers"]
    blocker_urls = src["blocker_urls"]
    dna_res = build_engine_source_dna(nb_df, stale_cutoff_year=2023)

    # 1. Engine-Specific Source DNA (Aleyda Solis / Kevin Indig / Ahrefs: every AI engine has its own source pool!)
    dna_df = dna_res["engine_dna"]
    if not dna_df.empty:
        with st.container(border=True):
            render_section(
                "Engine-Specific Source DNA (Why One PR Strategy Doesn't Fit Every AI)",
                "Each AI engine draws from a different mix of medical sites, retail, blogs, and listicles — target the exact websites each engine trusts",
            )
            dna_rows = []
            for _, r in dna_df.iterrows():
                doms = [x.strip() for x in str(r["Top 4 Domains Driving This Engine"]).split(",") if x.strip()]
                dom_pills = "".join(f'<span class="pill-slate">{html.escape(x)}</span>' for x in doms)
                dna_rows.append([
                    f'<strong>{html.escape(r["AI Platform"])}</strong><br><span style="font-size:0.74rem;color:#6B7280;">{int(r["Total Citations"]):,} links</span>',
                    f'<span class="pill-blue">{html.escape(r["Primary Source Type"])}</span>',
                    f'<span style="font-size:0.82rem;color:#4B5563;">{html.escape(r["Secondary Source Type"])}</span>',
                    dom_pills,
                ])
            render_editorial_table(
                ["AI Engine", "Primary Content Type", "Secondary Type", "Top 4 Domains Cited"],
                dna_rows,
            )

        st.write("")

    # 2. Blocker vs. Kingmaker 3PP Websites + Outdated / Stale Citations
    with st.container(border=True):
        render_section(
            "Websites Driving AI's Brand Choices (Non-Branded 3rd-Party Sites)",
            f"Left: External websites that cause competitor shutouts when cited • Right: Websites where {own_brand} wins",
        )
        cl, cr = st.columns(2, gap="medium")
        with cl:
            st.markdown("##### Blocker Sites (Rivals Win When Cited)")
            if blockers.empty:
                st.info("No recurring blocker sites in this selection.")
            else:
                b_rows = []
                for _, r in blockers.head(8).iterrows():
                    wr = float(r["Our Win Rate %"])
                    b_rows.append([
                        f'<strong>{html.escape(r["Domain"])}</strong>',
                        f'<span class="pill-rose">{wr:.0f}% win</span>',
                        f'{int(r["Answers Where Rivals Shut Us Out"])}',
                        f'<span class="pill-slate">{html.escape(r["Rivals Benefiting"])}</span>',
                    ])
                render_editorial_table(["Website", "Our Win Rate", "Shutouts", "Who Wins"], b_rows)

        with cr:
            st.markdown("##### Kingmaker Sites (We Win When Cited)")
            if kingmakers.empty:
                st.info("No recurring kingmaker sites in this selection.")
            else:
                k_rows = []
                for _, r in kingmakers.head(8).iterrows():
                    wr = float(r["Our Win Rate %"])
                    k_rows.append([
                        f'<strong>{html.escape(r["Domain"])}</strong>',
                        f'<span class="pill-green">{wr:.0f}% win</span>',
                        f'{int(r["Answers Where We Win"])}',
                        f'<span class="pill-slate">{html.escape(str(r["Main Topic"]).split(". ", 1)[-1])}</span>',
                    ])
                render_editorial_table(["Website", "Our Win Rate", "Wins", "Topic"], k_rows)

        if not blocker_urls.empty:
            st.write("")
            st.markdown("##### Top Specific Articles to Pitch or Update (Shutout URLs)")
            u_rows = []
            for _, r in blocker_urls.head(10).iterrows():
                short_u = r["URL"][:65] + ("…" if len(r["URL"]) > 65 else "")
                u_rows.append([
                    f'<a href="{html.escape(r["URL"])}" target="_blank">{html.escape(r["Domain"])}</a><br><span style="font-size:0.74rem;color:#6B7280;">{html.escape(short_u)}</span>',
                    f'<span class="pill-rose">{int(r["Shutout Answers Citing This URL"])} shutouts</span>',
                    f'<span class="pill-slate">{html.escape(r["Rivals Recommended"] or "—")}</span>',
                ])
            render_editorial_table(["Article URL", "Impact", "Rivals Featured"], u_rows)

        stale_df = dna_res["stale_urls"]
        if not stale_df.empty:
            with st.expander(f"Freshness Alert: {len(stale_df)} Outdated Articles (Dated ≤2023) Still Cited by AI"):
                st.caption("AI models favor fresh content — outdated 2019–2023 listicles and tests still cited by AI are high-leverage refresh/PR opportunities.")
                st_rows = []
                for _, r in stale_df.head(12).iterrows():
                    st_rows.append([
                        f'<span class="pill-amber">{int(r["Year"])}</span>',
                        f'<a href="{html.escape(r["URL"])}" target="_blank">{html.escape(r["Domain"])}</a>',
                        f'{int(r["Times Cited"])}×',
                        f'<span class="pill-slate">{html.escape(r["AI Platforms"])}</span>',
                        f'{html.escape(r["Own Brand In Answer"])}',
                    ])
                render_editorial_table(["Year", "Outdated Article", "Cited", "AI Platforms", f"{own_brand} Named"], st_rows)

    st.write("")

    # 3. Before vs. After Answer & Cited Source Diff (if 2+ dates exist)
    diff_res: Optional[Dict[str, Any]] = None
    dates = sorted(filtered_all_dates["Date_str"].unique().tolist())
    if len(dates) >= 2:
        with st.container(border=True):
            render_section(
                "Before vs. After: How AI Rewrote Answers Between Runs",
                "Apples-to-Apples comparison on the exact same prompts — shows text changes AND which websites were dropped or added",
            )
            d1, d2 = st.columns(2)
            with d1:
                da = st.selectbox("Earlier Run (Before):", dates[:-1], index=max(0, len(dates) - 2), key="ch_da")
            with d2:
                later = [d for d in dates if d > da] or dates
                db = st.selectbox("Later Run (After):", later, index=len(later) - 1, key="ch_db")

            diff_res = compute_forensic_run_diff(filtered_all_dates, da, db, fair_l4l=fair_l4l)
            paired = diff_res["paired_diffs"]
            if not paired.empty:
                gains = int((paired["Shift_Type"] == "Started Mentioning Us (Gain)").sum())
                losses = int((paired["Shift_Type"] == "Stopped Mentioning Us (Loss)").sum())
                tone_ch = int(paired["Shift_Type"].str.startswith("Tone Changed").sum())
                s1, s2, s3 = st.columns(3, gap="small")
                with s1:
                    render_stat_card("Started Mentioning Us", f"+{gains}", "Gains", "green", f"Common prompts: {diff_res['meta']['common_prompts']:,}", tooltip="Overlapping prompts where our brand was absent in Run A and appeared in Run B.")
                with s2:
                    render_stat_card("Stopped Mentioning Us", f"-{losses}", "Losses", "rose", "Disappeared between runs", tooltip="Overlapping prompts where our brand appeared in Run A but disappeared in Run B.")
                with s3:
                    render_stat_card("Tone / Framing Shifted", f"{tone_ch}", "Tone", "blue", "Recommendation or caution changed", tooltip="Overlapping prompts where AI changed how it framed our brand (e.g., Recommended -> Neutral or Skeptical).")

                st.write("")
                changed = paired[paired["Shift_Type"] != "Unchanged"].reset_index(drop=True)
                if not changed.empty:
                    sh_pick = st.selectbox("Filter shift:", ["All Changes"] + sorted(changed["Shift_Type"].unique().tolist()), key="ch_sh")
                    dv = changed if sh_pick == "All Changes" else changed[changed["Shift_Type"] == sh_pick].reset_index(drop=True)
                    lbls = [f"[{r['AI Platform']} • {r['Shift_Type']}] {r['Prompt (English)'][:95]}" for _, r in dv.head(100).iterrows()]
                    pk = st.selectbox("Pick a question to compare Before vs. After:", range(len(lbls)), format_func=lambda i: lbls[i], key="ch_pk")
                    row = dv.iloc[pk]

                    drop_chips = "".join(f'<span class="src-chip src-chip-drop">− {html.escape(x.strip())}</span>' for x in str(row["Domains Dropped"]).split(",") if x.strip() and x.strip() != "—")
                    new_chips = "".join(f'<span class="src-chip src-chip-new">+ {html.escape(x.strip())}</span>' for x in str(row["New Domains Cited"]).split(",") if x.strip() and x.strip() != "—")
                    st.markdown(
                        '<div class="src-strip"><span style="font-size:0.75rem;font-weight:700;color:#6B7280;">Source changes:</span> '
                        + (drop_chips if drop_chips else '<span style="font-size:0.75rem;color:#9CA3AF;">None dropped</span>') + " "
                        + (new_chips if new_chips else '<span style="font-size:0.75rem;color:#9CA3AF;">None added</span>') + "</div>",
                        unsafe_allow_html=True,
                    )

                    cl, cr = st.columns(2, gap="medium")
                    with cl:
                        st.caption(f"**Before ({da})** • {row['outcome_A']} • {row['word_count_A']} words")
                        st.markdown(highlight_forensic_html(row["clean_body_A"], brand_config, language), unsafe_allow_html=True)
                    with cr:
                        st.caption(f"**After ({db})** • {row['outcome_B']} • {row['word_count_B']} words")
                        st.markdown(highlight_forensic_html(row["clean_body_B"], brand_config, language), unsafe_allow_html=True)

    st.write("")

    # 4. Clean Export & Data Health Summary Bar
    with st.container(border=True):
        c_ex1, c_ex2 = st.columns([1.4, 1], gap="medium")
        with c_ex1:
            render_section("Export Full Deep-Dive Workbook (.xlsx)", "14 diagnostic sheets: Plain-English Glossary, Blind Spots, Multi-Run Stability, Ghost Citations, Proof Points, Engine DNA, Stale URLs & Diffs")
            if st.button("Prepare Excel Export (.xlsx)", type="primary"):
                with st.spinner("Building Excel workbook..."):
                    xb = build_forensics_excel(
                        battleground_df=battle_df,
                        queue_df=queue_df,
                        stability_res=stab_res,
                        proof_matrix_df=proof_mat,
                        ghost_res=ghost_res,
                        pushback_df=pushback_df,
                        engine_dna_res=dna_res,
                        kingmakers_df=kingmakers,
                        blockers_df=blockers,
                        blocker_urls_df=blocker_urls,
                        diff_res=diff_res,
                        audit=audit,
                    )
                st.download_button(
                    f"Download {region_code}_{own_brand}_Response_Analysis.xlsx",
                    data=xb,
                    file_name=f"{region_code}_{own_brand}_Response_Analysis.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
        with c_ex2:
            render_section("Data Hygiene Summary", "Automatic protection applied before analysis")
            st.markdown(
                f'<div style="font-size:0.84rem;color:#374151;line-height:1.7;">'
                f'• Raw rows uploaded: <strong>{audit["total_rows"]:,}</strong><br>'
                f'• Clean unique answers used: <strong>{audit["valid_unique_rows"]:,}</strong><br>'
                f'• Failed / blank rows excluded: <strong>{audit["error_rows"]:,}</strong><br>'
                f'• Duplicates removed: <strong>{audit["dup_rows"]:,}</strong>'
                f'</div>',
                unsafe_allow_html=True,
            )

    render_term_notes("changes_sources", "Notes: What do Engine Source DNA, Blocker/Kingmaker Sites & Freshness Alerts mean?")
