"""Nexus GEO Narrative & LLM Behavior Analyzer — Main Streamlit Application."""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st

from core.analyzer import analyze_corpus, compute_rag_kpis
from core.citations import analyze_citations
from core.coverage import apply_hygiene_and_topic_fixes, apply_like_for_like, compute_coverage_audit
from core.discovery import discover_brands_freeflow, parse_brand_table_to_config
from core.loader import (
    detect_region_code,
    guess_column_mapping,
    load_json_config,
    prepare_dataset,
    read_uploaded_files,
)
from ui.tab_behavior import render_behavior_tab
from ui.tab_coverage import render_coverage_tab
from ui.tab_drift import render_drift_tab
from ui.tab_evidence import render_evidence_tab
from ui.tab_narrative import render_narrative_tab
from ui.tab_scorecard import render_scorecard_tab

st.set_page_config(
    page_title="Nexus GEO Narrative & Behavior Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_read_files(file_blobs: Tuple[Tuple[str, bytes], ...]) -> Tuple[pd.DataFrame, List[str]]:
    class _MemFile:
        def __init__(self, name: str, data: bytes):
            self.name = name
            self._data = data

        def getvalue(self) -> bytes:
            return self._data

    objs = [_MemFile(n, b) for n, b in file_blobs]
    return read_uploaded_files(objs)


@st.cache_data(show_spinner=False)
def _cached_prepare_and_audit(
    raw_df: pd.DataFrame,
    col_map_json: str,
    language: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    import json
    col_map = json.loads(col_map_json)
    prepared = prepare_dataset(raw_df, col_map=col_map, language=language)
    audit = compute_coverage_audit(prepared)
    return prepared, audit


@st.cache_data(show_spinner=False)
def _cached_discover_brands(
    clean_df: pd.DataFrame,
    primary_brand: str,
    primary_aliases: Tuple[str, ...],
    sister_brands: Tuple[str, ...],
    language: str,
) -> pd.DataFrame:
    return discover_brands_freeflow(
        clean_df,
        primary_brand=primary_brand,
        primary_aliases=list(primary_aliases),
        sister_brands=list(sister_brands),
        language=language,
    )


@st.cache_data(show_spinner=False)
def _cached_analyze(
    clean_df: pd.DataFrame,
    brand_config_json: str,
    language: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    import json
    brand_config = json.loads(brand_config_json)
    return analyze_corpus(clean_df, brand_config=brand_config, language=language)


@st.cache_data(show_spinner=False)
def _cached_citations(
    analyzed_df: pd.DataFrame,
    bcom_domains: Tuple[str, ...],
    sister_domains: Tuple[str, ...],
    competitor_names: Tuple[str, ...],
) -> Dict[str, Any]:
    return analyze_citations(
        analyzed_df,
        bcom_domains=list(bcom_domains),
        sister_domains=list(sister_domains),
        competitor_names=list(competitor_names),
    )


def main() -> None:
    import json

    regions_cfg = load_json_config("regions.json")

    st.title("Nexus GEO Narrative & LLM Behavior Analyzer")
    st.caption(
        "Region-agnostic GEO analysis for UK, ES, FR, DE, PL & RO — built around Coverage Audits, "
        "Free-Flow Brand Discovery, Brand vs. Competitor Framing, Response Archetypes, and L4L LLM Drift."
    )

    with st.sidebar:
        st.header("1. Upload Nexus Raw Exports")
        uploaded_files = st.file_uploader(
            "Upload 1 or more Nexus raw exports (.xlsx or .csv)",
            type=["xlsx", "xls", "csv"],
            accept_multiple_files=True,
        )

    if not uploaded_files:
        st.info(
            "Upload a Nexus raw responses export (.xlsx or .csv) from the sidebar to begin. "
            "Works automatically across **UK, ES, FR, DE, PL, and RO**—no pre-defined competitor lists needed."
        )
        col_i1, col_i2, col_i3 = st.columns(3)
        col_i1.markdown(
            "**1. Coverage First**  \nCatches `'No Response'` failures, duplicate prompts, "
            "Topic typos, prompt-set churn, and underlying Model upgrades before any chart runs."
        )
        col_i2.markdown(
            "**2. Free-Flow Narrative Analysis**  \nAuto-discovers brands directly from your responses, "
            "then shows *what* LLMs say about your brand vs. competitors across 10 baby-care pillars."
        )
        col_i3.markdown(
            "**3. LLM Behavior & L4L Drift**  \nTracks response archetypes, hedging, formatting shifts, "
            "and side-by-side Before vs. After prompt diffs strictly on overlapping prompts."
        )
        return

    file_blobs = tuple((f.name, f.getvalue()) for f in uploaded_files)
    with st.spinner("Reading uploaded Nexus file(s)..."):
        raw_df, source_names = _cached_read_files(file_blobs)

    if raw_df.empty:
        st.error("Uploaded file(s) contained no rows.")
        return

    guessed_map = guess_column_mapping(list(raw_df.columns))
    detected_region = detect_region_code(raw_df, guessed_map.get("Country"))

    with st.sidebar:
        st.header("2. Market & Schema Settings")
        region_keys = list(regions_cfg.keys())
        default_reg_idx = region_keys.index(detected_region) if detected_region in region_keys else 0
        region_code = st.selectbox(
            "Detected Market (auto-switches language & primary brand)",
            region_keys,
            index=default_reg_idx,
            format_func=lambda k: regions_cfg[k]["name"],
        )
        reg = regions_cfg[region_code]
        language = reg["language"]

        primary_brand_input = st.text_input("Primary Brand Name", value=reg["primary_brand"])
        bcom_input = st.text_input("B.com Domain(s) (comma-separated)", value=", ".join(reg["bcom_domains"]))
        bcom_domains = tuple(d.strip() for d in bcom_input.split(",") if d.strip())
        sister_domains = tuple(reg.get("sister_domains", []))
        merge_sister = st.toggle(
            f"Merge Sister/Global Brand ({', '.join(reg.get('sister_brands', []))}) into {primary_brand_input}",
            value=False,
            help="OFF keeps global brand leakage (e.g. Pampers in Spain) visible separately.",
        )

        # Optional column mapping override
        with st.expander("Column Mapping (Auto-Detected)"):
            all_cols = ["(None)"] + [c for c in raw_df.columns if c != "_source_file"]
            col_map: Dict[str, Any] = {}
            for canon in [
                "Date", "Country", "Topic", "Sub-topic", "Search Intent",
                "Branded / Non-Branded", "AI Platform", "Model",
                "Prompt", "LLM Response", "Prompt (English)", "Prompt ID", "Citations",
            ]:
                guess = guessed_map.get(canon)
                idx = all_cols.index(guess) if guess in all_cols else 0
                chosen = st.selectbox(canon, all_cols, index=idx, key=f"map_{canon}")
                col_map[canon] = None if chosen == "(None)" else chosen

        st.header("3. Data Hygiene & Like-for-Like")
        exclude_errors = st.toggle("Exclude 'No Response' & Error Rows", value=True)
        deduplicate = st.toggle("Deduplicate (Date + Platform + Prompt)", value=True)
        merge_typos = st.toggle("Auto-Merge Near-Duplicate Topic Typos", value=True)
        strict_l4l = st.toggle(
            "Like-for-Like (L4L) Switch",
            value=True,
            help="When multiple Run Dates are selected, restrict all KPIs & charts strictly to overlapping Prompt x Platform pairs.",
        )

    if not col_map.get("LLM Response") or not col_map.get("Prompt"):
        st.error("Please map both **Prompt** and **LLM Response** columns in the sidebar Column Mapping expander.")
        return

    with st.spinner("Running pre-flight coverage & data health audit..."):
        prepared_df, audit = _cached_prepare_and_audit(
            raw_df,
            col_map_json=json.dumps(col_map, sort_keys=True),
            language=language,
        )

    clean_df = apply_hygiene_and_topic_fixes(
        prepared_df,
        exclude_errors=exclude_errors,
        deduplicate=deduplicate,
        merge_topic_typos=merge_typos,
        topic_typos_df=audit["topic_typos"],
    )

    if clean_df.empty:
        st.error("No valid rows remain after hygiene filtering.")
        return

    # Pass 1: Free-Flow Brand Discovery
    with st.spinner("Discovering brands directly from responses..."):
        prim_aliases = tuple(dict.fromkeys([primary_brand_input] + reg.get("primary_aliases", [])))
        discovered_df = _cached_discover_brands(
            clean_df,
            primary_brand=primary_brand_input,
            primary_aliases=prim_aliases,
            sister_brands=tuple(reg.get("sister_brands", [])),
            language=language,
        )

    # Sidebar Slice Filters
    with st.sidebar:
        st.header("4. Analysis Slice Filters")
        all_dates = sorted(clean_df["Date_str"].unique().tolist())
        # Default to latest run for clean single-run view, or all if <=2 runs
        default_dates = [all_dates[-1]] if len(all_dates) > 2 else all_dates
        sel_dates = st.multiselect(
            "Run Date(s) for Main Tabs (Drift Tab picks its own Run A vs B)",
            all_dates,
            default=default_dates,
        )
        if not sel_dates:
            sel_dates = all_dates

        all_plats = sorted(clean_df["AI Platform"].unique().tolist())
        sel_plats = st.multiselect("AI Platform(s)", all_plats, default=all_plats)

        all_topics = sorted(clean_df["Topic"].unique().tolist())
        sel_topics = st.multiselect("Topic(s)", all_topics, default=all_topics)

        all_bnb = sorted(clean_df["Branded / Non-Branded"].unique().tolist())
        sel_bnb = st.multiselect("Branded / Non-Branded", all_bnb, default=all_bnb)

        all_intents = sorted(clean_df["Search Intent"].unique().tolist())
        sel_intents = st.multiselect("Search Intent", all_intents, default=all_intents)

    # Tabs (Coverage + Free-Flow Brand Editor first so edits immediately feed all analytics tabs)
    tabs = st.tabs([
        "1. Coverage & Brand Discovery",
        "2. What AI Says (Narrative)",
        "3. How AI Answers (Behavior)",
        "4. How LLMs Change (Drift L4L)",
        "5. Scorecard, Co-Mentions & Citations",
        "6. Evidence Inspector & QBR Export",
    ])

    with tabs[0]:
        verified_brands_df = render_coverage_tab(
            audit=audit,
            discovered_brands_df=discovered_df,
            region_code=region_code,
        )

    brand_config = parse_brand_table_to_config(verified_brands_df, merge_sister_into_own=merge_sister)

    # Full-corpus deterministic analysis using verified free-flow brand set
    with st.spinner("Analyzing narratives, positions, stances & response archetypes across corpus..."):
        analyzed_full_df, _ = _cached_analyze(
            clean_df,
            brand_config_json=json.dumps(brand_config, sort_keys=True),
            language=language,
        )

    # Apply sidebar filters to produce filtered_df
    slice_mask = (
        analyzed_full_df["Date_str"].isin(sel_dates)
        & analyzed_full_df["AI Platform"].isin(sel_plats)
        & analyzed_full_df["Topic"].isin(sel_topics)
        & analyzed_full_df["Branded / Non-Branded"].isin(sel_bnb)
        & analyzed_full_df["Search Intent"].isin(sel_intents)
    )
    filtered_df = analyzed_full_df[slice_mask].copy()

    # Apply global L4L switch if multiple dates are selected in sidebar
    l4l_banner_meta = None
    if len(sel_dates) > 1 and strict_l4l:
        filtered_df, l4l_banner_meta = apply_like_for_like(filtered_df, sel_dates, strict_platform_match=True)

    # Recompute slice-specific benchmark, co-mentions, citations, and RAG KPIs on filtered_df
    if not filtered_df.empty:
        _, slice_summary = _cached_analyze(
            filtered_df,
            brand_config_json=json.dumps(brand_config, sort_keys=True),
            language=language,
        )
        brand_benchmark = slice_summary["brand_benchmark"]
        comention_df = slice_summary["comention_df"]

        competitors_tuple = tuple(
            b for b, r in brand_config["role_map"].items() if r == "Competitor"
        )
        citations_res = _cached_citations(
            filtered_df,
            bcom_domains=bcom_domains,
            sister_domains=sister_domains,
            competitor_names=competitors_tuple,
        )
        rag_kpis = compute_rag_kpis(filtered_df, citation_sov_pct=citations_res["bcom_sov_pct"])
    else:
        brand_benchmark = pd.DataFrame()
        comention_df = pd.DataFrame()
        citations_res = {
            "total_citations": 0, "bcom_sov_pct": 0.0, "sister_sov_pct": 0.0,
            "bucket_summary": pd.DataFrame(), "domain_summary": pd.DataFrame(),
            "third_party_opportunities": pd.DataFrame(), "caution_sources": pd.DataFrame(),
        }
        rag_kpis = {}

    if l4l_banner_meta and l4l_banner_meta["enabled"]:
        st.info(
            f"**Global Like-for-Like Active across {len(sel_dates)} dates:** "
            f"{l4l_banner_meta['common_prompts']:,} common prompts ({l4l_banner_meta['l4l_rows']:,} matched rows; "
            f"{l4l_banner_meta['dropped_rows']:,} non-overlapping rows excluded)."
        )
    elif len(sel_dates) > 1 and not strict_l4l:
        st.warning(
            f"Multiple run dates selected ({', '.join(sel_dates)}) with **Like-for-Like OFF**. "
            "Prompt-set changes between runs may skew headline numbers."
        )

    with tabs[1]:
        narrative_matrix = render_narrative_tab(
            filtered_df=filtered_df,
            brand_config=brand_config,
            brand_benchmark=brand_benchmark,
            language=language,
            sub_lines=reg.get("sub_lines", []),
        )

    with tabs[2]:
        archetype_export = render_behavior_tab(
            filtered_df=filtered_df,
            own_brand=brand_config["own_brand"],
        )

    # For Drift tab, apply Platform / Topic / Intent filters across ALL dates so user can compare any Run A vs Run B
    drift_base = analyzed_full_df[
        analyzed_full_df["AI Platform"].isin(sel_plats)
        & analyzed_full_df["Topic"].isin(sel_topics)
        & analyzed_full_df["Search Intent"].isin(sel_intents)
    ].copy()

    with tabs[3]:
        drift_res = render_drift_tab(
            base_df=drift_base,
            brand_config=brand_config,
            language=language,
            strict_l4l=strict_l4l,
        )

    with tabs[4]:
        render_scorecard_tab(
            filtered_df=filtered_df,
            rag_kpis=rag_kpis,
            brand_benchmark=brand_benchmark,
            comention_df=comention_df,
            citations_res=citations_res,
            own_brand=brand_config["own_brand"],
        )

    with tabs[5]:
        render_evidence_tab(
            filtered_df=filtered_df,
            brand_config=brand_config,
            language=language,
            region_code=region_code,
            coverage_audit=audit,
            rag_kpis=rag_kpis,
            brand_benchmark=brand_benchmark,
            narrative_matrix=narrative_matrix,
            archetype_df=archetype_export,
            comention_df=comention_df,
            citations_res=citations_res,
            drift_res=drift_res,
        )


if __name__ == "__main__":
    main()
