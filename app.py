"""Nexus GEO Studio — Modern Executive Client Report (UK, ES, FR, DE, PL, RO)."""
from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from core.analyzer import analyze_corpus, compute_executive_kpis, summarize_analyzed_slice
from core.citations import analyze_citations
from core.coverage import apply_hygiene_and_topic_fixes, compute_coverage_audit
from core.discovery import discover_brands_freeflow, parse_brand_table_to_config
from core.loader import (
    detect_region_code,
    guess_column_mapping,
    load_json_config,
    prepare_dataset,
    read_uploaded_files,
)
from core.narrative import build_brand_narrative_matrix, compute_run_comparison
from ui.styles import inject_studio_css, render_hero_banner
from ui.tab_competitors import render_competitors_tab
from ui.tab_happening import render_happening_tab
from ui.tab_setup import render_brand_reviewer_section, render_setup_rest
from ui.tab_surprises import render_surprises_tab
from ui.tab_why import render_why_tab

st.set_page_config(
    page_title="GEO Studio — AI Brand Report",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _read_files(file_blobs: Tuple[Tuple[str, bytes], ...]) -> pd.DataFrame:
    class _Mem:
        def __init__(self, n: str, b: bytes):
            self.name = n
            self._b = b

        def getvalue(self) -> bytes:
            return self._b

    df, _ = read_uploaded_files([_Mem(n, b) for n, b in file_blobs])
    return df


@st.cache_data(show_spinner=False)
def _prepare_and_audit(raw_df: pd.DataFrame, col_map_json: str, language: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    prepared = prepare_dataset(raw_df, col_map=json.loads(col_map_json), language=language)
    return prepared, compute_coverage_audit(prepared)


@st.cache_data(show_spinner=False)
def _discover(
    clean_df: pd.DataFrame,
    primary: str,
    aliases: Tuple[str, ...],
    sisters: Tuple[str, ...],
    language: str,
    groups_json: str,
) -> pd.DataFrame:
    return discover_brands_freeflow(
        clean_df,
        primary,
        list(aliases),
        list(sisters),
        language=language,
        known_brand_groups=json.loads(groups_json),
    )


@st.cache_data(show_spinner=False)
def _analyze(clean_df: pd.DataFrame, bcfg_json: str, language: str) -> pd.DataFrame:
    return analyze_corpus(clean_df, brand_config=json.loads(bcfg_json), language=language)


@st.cache_data(show_spinner=False)
def _citations(df: pd.DataFrame, bcom: Tuple[str, ...], sister: Tuple[str, ...], comps: Tuple[str, ...]) -> Dict[str, Any]:
    return analyze_citations(df, list(bcom), list(sister), list(comps))


def main() -> None:
    inject_studio_css()
    regions_cfg = load_json_config("regions.json")

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo">G</div>
                <div>
                    <div class="sidebar-title">GEO Studio</div>
                    <div class="sidebar-sub">AI Visibility &amp; Brand Story</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Upload Nexus Export (.xlsx or .csv)",
            type=["xlsx", "xls", "csv"],
            accept_multiple_files=True,
        )

    if not uploaded:
        render_hero_banner(
            brand="AI Brand Visibility",
            market_label="6 European Markets",
            report_date="Ready to Upload",
            scope_label="UK • ES • FR • DE • PL • RO",
            row_count=0,
        )
        st.markdown(
            """
            <div class="welcome-grid">
                <div class="welcome-tile">
                    <div class="welcome-num">01 • What's Happening</div>
                    <div class="welcome-h">Executive Scorecards</div>
                    <div class="welcome-p">Plain-English summary, traffic-light KPIs with Generic vs. Branded context, and fair month-over-month trends.</div>
                </div>
                <div class="welcome-tile">
                    <div class="welcome-num">02 • Why It's Happening</div>
                    <div class="welcome-h">AI Framing &amp; Sources</div>
                    <div class="welcome-p">See how AI describes your brand, what it praises vs. cautions, which websites shape its view, and read real answers.</div>
                </div>
                <div class="welcome-tile">
                    <div class="welcome-num">03 • Competitors</div>
                    <div class="welcome-h">Rival Lanes &amp; Matchups</div>
                    <div class="welcome-p">Auto-discovers local competitors from your file, separates mentions from recommendations, and compares brands side-by-side.</div>
                </div>
                <div class="welcome-tile">
                    <div class="welcome-num">04 • Surprises &amp; Wins</div>
                    <div class="welcome-h">Blind Spots &amp; PR Targets</div>
                    <div class="welcome-p">Uncovers hidden opportunities: zero-brand questions, global spillover, AI model updates, Before/After diffs &amp; 3PP pitches.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    with st.spinner("Reading Nexus file(s)..."):
        raw_df = _read_files(tuple((f.name, f.getvalue()) for f in uploaded))

    if raw_df.empty:
        st.error("The uploaded file appears to be empty.")
        return

    guessed_map = guess_column_mapping(list(raw_df.columns))
    detected_region = detect_region_code(raw_df, guessed_map.get("Country"))

    with st.sidebar:
        st.markdown("##### Report Controls")
        region_keys = list(regions_cfg.keys())
        region_code = st.selectbox(
            "Market",
            region_keys,
            index=region_keys.index(detected_region) if detected_region in region_keys else 0,
            format_func=lambda k: f"{regions_cfg[k]['flag']} {regions_cfg[k]['name']}",
        )
        reg = regions_cfg[region_code]
        language = reg["language"]

        with st.expander("Agency Settings (Optional)"):
            primary_brand_in = st.text_input("Brand Name", value=reg["primary_brand"])
            bcom_in = st.text_input("Brand Website(s)", value=", ".join(reg["bcom_domains"]))
            bcom_domains = tuple(d.strip() for d in bcom_in.split(",") if d.strip())
            sister_domains = tuple(reg.get("sister_domains", []))
            merge_sister = st.toggle(
                f"Merge Global Brand ({', '.join(reg.get('sister_brands', []))}) into {primary_brand_in}",
                value=False,
            )
            exclude_errors = st.toggle("Ignore Blank / 'No Response' Rows", value=True)
            deduplicate = st.toggle("Remove Duplicate Rows", value=True)
            merge_typos = st.toggle("Fix Minor Topic Typos", value=True)

            st.caption("Column Auto-Mapping")
            all_cols = ["(None)"] + [c for c in raw_df.columns if c != "_source_file"]
            col_map: Dict[str, Any] = {}
            for canon in [
                "Date", "Country", "Topic", "Sub-topic", "Search Intent",
                "Branded / Non-Branded", "AI Platform", "Model",
                "Prompt", "LLM Response", "Prompt (English)", "Prompt ID", "Citations",
            ]:
                g = guessed_map.get(canon)
                idx = all_cols.index(g) if g in all_cols else 0
                ch = st.selectbox(canon, all_cols, index=idx, key=f"m_{canon}")
                col_map[canon] = None if ch == "(None)" else ch

    if not col_map.get("Prompt") or not col_map.get("LLM Response"):
        st.error("Could not find the Prompt or LLM Response columns. Open 'Agency Settings' on the left to map them.")
        return

    with st.spinner("Auditing data quality..."):
        prepared_df, audit = _prepare_and_audit(raw_df, json.dumps(col_map, sort_keys=True), language)

    clean_df = apply_hygiene_and_topic_fixes(
        prepared_df,
        exclude_errors=exclude_errors,
        deduplicate=deduplicate,
        merge_topic_typos=merge_typos,
        topic_typos_df=audit["topic_typos"],
    )
    if clean_df.empty:
        st.error("No valid answers remain after removing empty/error rows.")
        return

    with st.spinner("Discovering brands in AI answers..."):
        prim_aliases = tuple(dict.fromkeys([primary_brand_in] + reg.get("primary_aliases", [])))
        discovered_df = _discover(
            clean_df,
            primary=primary_brand_in,
            aliases=prim_aliases,
            sisters=tuple(reg.get("sister_brands", [])),
            language=language,
            groups_json=json.dumps(reg.get("known_brand_groups", [])),
        )

    all_dates = sorted(clean_df["Date_str"].unique().tolist())
    with st.sidebar:
        selected_run = st.selectbox("Report Date", all_dates, index=len(all_dates) - 1)
        compare_run = None
        fair_l4l = True
        if len(all_dates) >= 2:
            prev_opts = [d for d in all_dates if d != selected_run]
            compare_run = st.selectbox("Compare Against", prev_opts, index=len(prev_opts) - 1)
            fair_l4l = st.toggle(
                "Fair Apples-to-Apples Trend",
                value=True,
                help="Only compares questions asked in BOTH runs so prompt additions never distort trends.",
            )

        topic_opts = ["All Topics"] + sorted(clean_df["Topic"].unique().tolist())
        sel_topic = st.selectbox("Topic", topic_opts, index=0)
        plat_opts = ["All AI Platforms"] + sorted(clean_df["AI Platform"].unique().tolist())
        sel_plat = st.selectbox("AI Platform", plat_opts, index=0)

    # Top Quick Scope Switcher (1-click flip between All / Generic Shopping / Branded)
    scope_choice = st.segmented_control(
        "Question Scope",
        ["All Questions", "Generic Shopping (Non-Branded)", "Branded Questions"],
        default="All Questions",
        label_visibility="collapsed",
    ) or "All Questions"

    tabs = st.tabs([
        "What's Happening",
        "Why It's Happening",
        "Competitors",
        "Surprises & Wins",
        "Data Health & Export",
    ])

    # Render Brand Editor inside Tab 5 first so edits feed Tabs 1–4 immediately
    with tabs[4]:
        verified_brands_df = render_brand_reviewer_section(discovered_df, region_code)

    brand_config = parse_brand_table_to_config(verified_brands_df, merge_sister_into_own=merge_sister)
    bcfg_json = json.dumps(brand_config, sort_keys=True)

    with st.spinner("Building your executive report..."):
        analyzed_full = _analyze(clean_df, bcfg_json, language)

    # Filter cleanly
    base_mask = pd.Series(True, index=analyzed_full.index)
    if scope_choice == "Generic Shopping (Non-Branded)":
        base_mask &= analyzed_full["Branded / Non-Branded"] == "Non-Branded"
    elif scope_choice == "Branded Questions":
        base_mask &= analyzed_full["Branded / Non-Branded"] == "Branded"
    if sel_topic != "All Topics":
        base_mask &= analyzed_full["Topic"] == sel_topic
    if sel_plat != "All AI Platforms":
        base_mask &= analyzed_full["AI Platform"] == sel_plat

    filtered_all_dates = analyzed_full[base_mask].copy()
    snapshot_df = filtered_all_dates[filtered_all_dates["Date_str"] == selected_run].copy()

    # Hero Banner right at the top (rendered after we know exact snapshot row count)
    # Place it cleanly inside Tab 1 header or via a placeholder above tabs — let's inject a clean summary header per-page!
    # Instant slice aggregation (no second regex pass!)
    if not snapshot_df.empty:
        snap_summary = summarize_analyzed_slice(snapshot_df, brand_config)
        brand_benchmark = snap_summary["brand_benchmark"]
        comention_df = snap_summary["comention_df"]
        comps_tuple = tuple(b for b, r in brand_config["role_map"].items() if r == "Competitor")
        citations_res = _citations(snapshot_df, bcom_domains, sister_domains, comps_tuple)
        kpis = compute_executive_kpis(snapshot_df, citation_sov_pct=citations_res["bcom_sov_pct"])

        nb_snap = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"]
        narr_input = nb_snap if len(nb_snap) >= 10 else snapshot_df
        mat_df, brand_sentences = build_brand_narrative_matrix(narr_input, brand_config, language=language, top_n_brands=10)
    else:
        brand_benchmark, comention_df, mat_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        brand_sentences = {}
        citations_res = {"total_citations": 0, "bcom_sov_pct": 0.0, "sister_sov_pct": 0.0, "domain_summary": pd.DataFrame(), "third_party_opportunities": pd.DataFrame(), "caution_sources": pd.DataFrame()}
        kpis = {}

    run_comp = None
    if compare_run and compare_run != selected_run and not filtered_all_dates.empty:
        da, db = (compare_run, selected_run) if compare_run < selected_run else (selected_run, compare_run)
        run_comp = compute_run_comparison(filtered_all_dates, date_a=da, date_b=db, fair_l4l=fair_l4l)

    with tabs[0]:
        render_hero_banner(
            brand=brand_config["own_brand"],
            market_label=f"{reg['flag']} {reg['name']}",
            report_date=selected_run,
            scope_label=scope_choice,
            row_count=len(snapshot_df),
        )
        plat_df, topic_df = render_happening_tab(
            filtered_df=snapshot_df,
            kpis=kpis,
            own_brand=brand_config["own_brand"],
            run_comp=run_comp,
            fair_l4l=fair_l4l,
        )

    with tabs[1]:
        render_why_tab(
            filtered_df=snapshot_df,
            brand_config=brand_config,
            mat_df=mat_df,
            citations_res=citations_res,
            language=language,
        )

    with tabs[2]:
        lanes_df = render_competitors_tab(
            filtered_df=snapshot_df,
            brand_config=brand_config,
            brand_benchmark=brand_benchmark,
            comention_df=comention_df,
            mat_df=mat_df,
            brand_sentences=brand_sentences,
            language=language,
        )

    with tabs[3]:
        render_surprises_tab(
            filtered_df=snapshot_df,
            brand_config=brand_config,
            sister_brands=reg.get("sister_brands", []),
            sub_lines=reg.get("sub_lines", []),
            audit=audit,
            citations_res=citations_res,
            run_comp=run_comp,
            language=language,
        )

    with tabs[4]:
        st.write("")
        render_setup_rest(
            filtered_df=snapshot_df,
            brand_config=brand_config,
            language=language,
            region_code=region_code,
            audit=audit,
            kpis=kpis,
            plat_df=plat_df,
            topic_df=topic_df,
            lanes_df=lanes_df,
            brand_benchmark=brand_benchmark,
            comention_df=comention_df,
            citations_res=citations_res,
            run_comp=run_comp,
        )


if __name__ == "__main__":
    main()
