"""Nexus GEO Response Reader — Clean Editorial Deep-Dive Workbench (UK, ES, FR, DE, PL, RO)."""
from __future__ import annotations

import html
import json
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from core.coverage import apply_hygiene_and_topic_fixes, compute_coverage_audit
from core.discovery import discover_brands_hybrid, parse_brand_table_to_config
from core.forensics import enrich_responses
from core.loader import (
    detect_region_code,
    guess_column_mapping,
    load_json_config,
    prepare_dataset,
    read_uploaded_files,
)
from ui.styles import inject_editorial_css
from ui.view_blindspots import render_blindspots_view
from ui.view_changes_sources import render_brand_settings_drawer, render_changes_sources_view
from ui.view_narrative import render_narrative_view
from ui.view_guide import render_guide_view
from ui.view_rivals import render_rivals_view

st.set_page_config(
    page_title="GEO Response Reader",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _read(file_blobs: Tuple[Tuple[str, bytes], ...]) -> pd.DataFrame:
    class _Mem:
        def __init__(self, n: str, b: bytes):
            self.name = n
            self._b = b

        def getvalue(self) -> bytes:
            return self._b

    df, _ = read_uploaded_files([_Mem(n, b) for n, b in file_blobs])
    return df


@st.cache_data(show_spinner=False)
def _prep(raw_df: pd.DataFrame, col_map_json: str, language: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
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
    known_json: str,
) -> pd.DataFrame:
    return discover_brands_hybrid(
        clean_df,
        primary,
        list(aliases),
        list(sisters),
        language=language,
        known_brand_groups=json.loads(groups_json),
        known_category_brands=json.loads(known_json),
    )


@st.cache_data(show_spinner=False)
def _enrich(
    clean_df: pd.DataFrame,
    bcfg_json: str,
    language: str,
    bcom_domains: Tuple[str, ...],
    sister_domains: Tuple[str, ...],
) -> pd.DataFrame:
    return enrich_responses(
        clean_df,
        brand_config=json.loads(bcfg_json),
        language=language,
        bcom_domains=list(bcom_domains),
        sister_domains=list(sister_domains),
    )


def main() -> None:
    inject_editorial_css()
    regions_cfg = load_json_config("regions.json")

    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <div class="sb-mark">G</div>
                <div>
                    <div class="sb-title">GEO Response Reader</div>
                    <div class="sb-sub">Deep-Dive Nexus Raw Answers</div>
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
        st.markdown(
            """
            <div class="hero-empty">
                <div class="top-eyebrow">Nexus Raw Response Intelligence</div>
                <div class="hero-empty-h">Understand What LLMs Are Actually Saying</div>
                <div class="hero-empty-p">
                    Skip generic scorecards. Upload any UK, Spain, France, Germany, Poland, or Romania Nexus export
                    to uncover exact blind spots, verifiable claims, AI pushback quotes, and the websites driving AI recommendations.
                </div>
            </div>
            <div class="feat-grid">
                <div class="feat-card">
                    <div class="feat-num">01 • Where We Lose</div>
                    <div class="feat-t">Sub-Topic Blind Spots</div>
                    <div class="feat-d">See exact sub-topics where rivals shut you out and compare Winning vs. Losing AI platforms side-by-side.</div>
                </div>
                <div class="feat-card">
                    <div class="feat-num">02 • What AI Says</div>
                    <div class="feat-t">Claims &amp; AI Pushback</div>
                    <div class="feat-d">Audit concrete proof points AI repeats (tests, certs, 0% claims, price) plus Branded questions where AI says "no proof".</div>
                </div>
                <div class="feat-card">
                    <div class="feat-num">03 • Us vs. Rivals</div>
                    <div class="feat-t">Same-Answer Quotes</div>
                    <div class="feat-d">Compare exact lines AI writes about your brand vs. a rival inside the same answer — ready for client slides.</div>
                </div>
                <div class="feat-card">
                    <div class="feat-num">04 • Changes &amp; Sources</div>
                    <div class="feat-t">Diffs &amp; Blocker Sites</div>
                    <div class="feat-d">See which external sites help rivals beat you, exact URLs to pitch, and Before vs. After answer rewrites.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    with st.spinner("Reading Nexus file(s)..."):
        raw_df = _read(tuple((f.name, f.getvalue()) for f in uploaded))
    if raw_df.empty:
        st.error("Uploaded file contains no rows.")
        return

    guessed_map = guess_column_mapping(list(raw_df.columns))
    detected_region = detect_region_code(raw_df, guessed_map.get("Country"))

    with st.sidebar:
        rkeys = list(regions_cfg.keys())
        region_code = st.selectbox(
            "Market",
            rkeys,
            index=rkeys.index(detected_region) if detected_region in rkeys else 0,
            format_func=lambda k: f"{regions_cfg[k]['flag']} {regions_cfg[k]['name']}",
        )
        reg = regions_cfg[region_code]
        language = reg["language"]

        with st.expander("Advanced Settings"):
            primary_brand_in = st.text_input("Primary Brand", value=reg["primary_brand"])
            bcom_in = st.text_input("Brand Website(s)", value=", ".join(reg["bcom_domains"]))
            bcom_domains = [d.strip() for d in bcom_in.split(",") if d.strip()]
            sister_domains = list(reg.get("sister_domains", []))
            merge_sister = st.toggle(f"Combine Sister Brand ({', '.join(reg.get('sister_brands', []))})", value=False)
            exclude_errors = st.toggle("Ignore 'No Response' & Errors", value=True)
            deduplicate = st.toggle("Remove Duplicates", value=True)
            merge_typos = st.toggle("Fix Minor Topic Typos", value=True)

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
        st.error("Open Advanced Settings on the left to map Prompt and LLM Response.")
        return

    with st.spinner("Cleaning answers & verifying brands..."):
        prepared_df, audit = _prep(raw_df, json.dumps(col_map, sort_keys=True), language)
        clean_df = apply_hygiene_and_topic_fixes(
            prepared_df,
            exclude_errors=exclude_errors,
            deduplicate=deduplicate,
            merge_topic_typos=merge_typos,
            topic_typos_df=audit["topic_typos"],
        )
        if clean_df.empty:
            st.error("No valid answers remain after cleaning.")
            return
        prim_aliases = tuple(dict.fromkeys([primary_brand_in] + reg.get("primary_aliases", [])))
        discovered_df = _discover(
            clean_df,
            primary=primary_brand_in,
            aliases=prim_aliases,
            sisters=tuple(reg.get("sister_brands", [])),
            language=language,
            groups_json=json.dumps(reg.get("known_brand_groups", [])),
            known_json=json.dumps(reg.get("known_category_brands", [])),
        )

    all_dates = sorted(clean_df["Date_str"].unique().tolist())
    with st.sidebar:
        selected_run = st.selectbox("Run Date", all_dates, index=len(all_dates) - 1)
        topic_opts = ["All Topics"] + sorted(clean_df["Topic"].unique().tolist())
        sel_topic = st.selectbox("Topic", topic_opts, index=0)
        plat_opts = ["All AI Platforms"] + sorted(clean_df["AI Platform"].unique().tolist())
        sel_plat = st.selectbox("AI Platform", plat_opts, index=0)
        fair_l4l = st.toggle("Fair Apples-to-Apples Diffs", value=True)

    # Clean Editorial Top Header
    st.markdown(
        f"""
        <div class="top-header">
            <div>
                <div class="top-eyebrow">AI Response Analysis • {html.escape(reg['flag'])} {html.escape(reg['name'])}</div>
                <div class="top-h1">{html.escape(primary_brand_in)} — Raw Response Deep-Dive</div>
            </div>
            <div class="top-meta">
                <span class="meta-pill">Run: {html.escape(selected_run)}</span>
                <span class="meta-pill">{html.escape(sel_topic)}</span>
                <span class="meta-pill">{html.escape(sel_plat)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "Where We Lose",
        "What AI Says",
        "Us vs. Rivals",
        "Changes & Sources",
        "Guide & Terms",
    ])

    with tabs[3]:
        verified_brands_df = render_brand_settings_drawer(discovered_df, region_code)

    brand_config = parse_brand_table_to_config(verified_brands_df, merge_sister_into_own=merge_sister)

    with st.spinner("Analyzing responses..."):
        enriched_full = _enrich(clean_df, json.dumps(brand_config, sort_keys=True), language, tuple(bcom_domains), tuple(sister_domains))

    mask = pd.Series(True, index=enriched_full.index)
    if sel_topic != "All Topics":
        mask &= enriched_full["Topic"] == sel_topic
    if sel_plat != "All AI Platforms":
        mask &= enriched_full["AI Platform"] == sel_plat

    filtered_all_dates = enriched_full[mask].copy()
    snapshot_df = filtered_all_dates[filtered_all_dates["Date_str"] == selected_run].copy()

    with tabs[0]:
        battle_df, queue_df, stab_res = render_blindspots_view(snapshot_df, filtered_all_dates, brand_config, language)

    with tabs[1]:
        proof_mat, pushback_df, ghost_res = render_narrative_view(snapshot_df, brand_config, reg.get("sub_lines", []), language)

    with tabs[2]:
        render_rivals_view(snapshot_df, brand_config, proof_mat, language)

    with tabs[3]:
        render_changes_sources_view(
            snapshot_df=snapshot_df,
            filtered_all_dates=filtered_all_dates,
            brand_config=brand_config,
            bcom_domains=bcom_domains,
            sister_domains=sister_domains,
            language=language,
            region_code=region_code,
            fair_l4l=fair_l4l,
            battle_df=battle_df,
            queue_df=queue_df,
            stab_res=stab_res,
            proof_mat=proof_mat,
            ghost_res=ghost_res,
            pushback_df=pushback_df,
            audit=audit,
        )

    with tabs[4]:
        render_guide_view(own_brand=brand_config["own_brand"])


if __name__ == "__main__":
    main()
