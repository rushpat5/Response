"""Nexus Response Forensics Workbench — Deep Qualitative & Structural Analysis of Raw LLM Answers."""
from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

from core.coverage import apply_hygiene_and_topic_fixes, compute_coverage_audit
from core.discovery import discover_brands_freeflow, parse_brand_table_to_config
from core.forensics import enrich_responses
from core.loader import (
    detect_region_code,
    guess_column_mapping,
    load_json_config,
    prepare_dataset,
    read_uploaded_files,
)
from ui.styles import inject_studio_css, render_hero_banner
from ui.tab_battleground import render_battleground_tab
from ui.tab_claims import render_claims_tab
from ui.tab_contrast import render_contrast_tab
from ui.tab_diff import render_diff_tab
from ui.tab_sources_export import render_brand_drawer, render_sources_and_export_tab

st.set_page_config(
    page_title="Response Forensics — Nexus GEO Workbench",
    page_icon="🔎",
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
def _enrich(clean_df: pd.DataFrame, bcfg_json: str, language: str) -> pd.DataFrame:
    return enrich_responses(clean_df, brand_config=json.loads(bcfg_json), language=language)


def main() -> None:
    inject_studio_css()
    regions_cfg = load_json_config("regions.json")

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo">RF</div>
                <div>
                    <div class="sidebar-title">Response Forensics</div>
                    <div class="sidebar-sub">Deep-Dive Nexus Raw Answers</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Upload Nexus Raw Export (.xlsx / .csv)",
            type=["xlsx", "xls", "csv"],
            accept_multiple_files=True,
        )

    if not uploaded:
        render_hero_banner(
            brand="Response Forensics Workbench",
            market_label="6 European Markets",
            report_date="Zero Scorecard Fluff",
            scope_label="UK • ES • FR • DE • PL • RO",
            row_count=0,
        )
        st.markdown(
            """
            <div class="welcome-grid">
                <div class="welcome-tile">
                    <div class="welcome-num">01 • Why We Win or Lose</div>
                    <div class="welcome-h">Sub-Topic Shutouts</div>
                    <div class="welcome-p">Pinpoints exact sub-topics &amp; 0/6 prompts where rivals shut you out — plus Winning vs. Losing Platform side-by-side diffs.</div>
                </div>
                <div class="welcome-tile">
                    <div class="welcome-num">02 • Claims &amp; Pushback</div>
                    <div class="welcome-h">Proof Points &amp; Skepticism</div>
                    <div class="welcome-p">Audits exact lab tests, certifications, 0% claims, lotion/price friction, and where Claude/ChatGPT say 'no independent proof'.</div>
                </div>
                <div class="welcome-tile">
                    <div class="welcome-num">03 • Same-Answer Contrast</div>
                    <div class="welcome-h">Us vs. Rival Quotes</div>
                    <div class="welcome-p">Extracts the exact bullets AI wrote for your brand vs. a competitor inside the SAME answer — ready for QBR slides.</div>
                </div>
                <div class="welcome-tile">
                    <div class="welcome-num">04 • Diffs &amp; Sources</div>
                    <div class="welcome-h">URL Diffs &amp; Blockers</div>
                    <div class="welcome-p">Tracks Before vs. After answer rewrites, Dropped vs. New cited URLs, and Kingmaker vs. Blocker 3rd-party sites.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    with st.spinner("Reading Nexus raw file(s)..."):
        raw_df = _read_files(tuple((f.name, f.getvalue()) for f in uploaded))

    if raw_df.empty:
        st.error("Uploaded file contains no rows.")
        return

    guessed_map = guess_column_mapping(list(raw_df.columns))
    detected_region = detect_region_code(raw_df, guessed_map.get("Country"))

    with st.sidebar:
        st.markdown("##### Deep-Dive Controls")
        rkeys = list(regions_cfg.keys())
        region_code = st.selectbox(
            "Market",
            rkeys,
            index=rkeys.index(detected_region) if detected_region in rkeys else 0,
            format_func=lambda k: f"{regions_cfg[k]['flag']} {regions_cfg[k]['name']}",
        )
        reg = regions_cfg[region_code]
        language = reg["language"]

        with st.expander("Schema & Hygiene Settings"):
            primary_brand_in = st.text_input("Primary Brand", value=reg["primary_brand"])
            bcom_in = st.text_input("Our Website(s)", value=", ".join(reg["bcom_domains"]))
            bcom_domains = [d.strip() for d in bcom_in.split(",") if d.strip()]
            sister_domains = list(reg.get("sister_domains", []))
            merge_sister = st.toggle(f"Merge Sister Brand ({', '.join(reg.get('sister_brands', []))})", value=False)
            exclude_errors = st.toggle("Exclude 'No Response' & Errors", value=True)
            deduplicate = st.toggle("Remove Duplicate Rows", value=True)
            merge_typos = st.toggle("Merge Minor Topic Typos", value=True)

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
        st.error("Map both Prompt and LLM Response under Schema & Hygiene Settings on the left.")
        return

    with st.spinner("Cleaning raw responses & auditing coverage..."):
        prepared_df, audit = _prepare_and_audit(raw_df, json.dumps(col_map, sort_keys=True), language)

    clean_df = apply_hygiene_and_topic_fixes(
        prepared_df,
        exclude_errors=exclude_errors,
        deduplicate=deduplicate,
        merge_topic_typos=merge_typos,
        topic_typos_df=audit["topic_typos"],
    )
    if clean_df.empty:
        st.error("No valid answers remain after hygiene filtering.")
        return

    with st.spinner("Auto-discovering brands from responses..."):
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
        selected_run = st.selectbox("Focus Run Date", all_dates, index=len(all_dates) - 1)
        fair_l4l = st.toggle("Fair Apples-to-Apples Diffs", value=True, help="Only compare prompts asked in both runs.")
        topic_opts = ["All Topics"] + sorted(clean_df["Topic"].unique().tolist())
        sel_topic = st.selectbox("Filter Topic", topic_opts, index=0)
        plat_opts = ["All AI Platforms"] + sorted(clean_df["AI Platform"].unique().tolist())
        sel_plat = st.selectbox("Filter AI Platform", plat_opts, index=0)

    tabs = st.tabs([
        "1. Why We Win or Lose",
        "2. Claims, Proof Points & Pushback",
        "3. Us vs. Competitor Quotes",
        "4. Before vs. After Diffs",
        "5. Source Forensics & Export",
    ])

    with tabs[4]:
        verified_brands_df = render_brand_drawer(discovered_df, region_code)

    brand_config = parse_brand_table_to_config(verified_brands_df, merge_sister_into_own=merge_sister)
    bcfg_json = json.dumps(brand_config, sort_keys=True)

    with st.spinner("Running forensic text & citation extraction..."):
        enriched_full = _enrich(clean_df, bcfg_json, language)

    mask = pd.Series(True, index=enriched_full.index)
    if sel_topic != "All Topics":
        mask &= enriched_full["Topic"] == sel_topic
    if sel_plat != "All AI Platforms":
        mask &= enriched_full["AI Platform"] == sel_plat

    filtered_all_dates = enriched_full[mask].copy()
    snapshot_df = filtered_all_dates[filtered_all_dates["Date_str"] == selected_run].copy()

    with tabs[0]:
        render_hero_banner(
            brand=f"{brand_config['own_brand']} — Response Forensics",
            market_label=f"{reg['flag']} {reg['name']}",
            report_date=selected_run,
            scope_label=sel_topic if sel_topic != "All Topics" else "All Topics",
            row_count=len(snapshot_df),
        )
        battle_df, queue_df = render_battleground_tab(snapshot_df, brand_config, language)

    with tabs[1]:
        proof_mat, pushback_df = render_claims_tab(snapshot_df, brand_config, reg.get("sub_lines", []), language)

    with tabs[2]:
        render_contrast_tab(snapshot_df, brand_config, language)

    with tabs[3]:
        diff_res = render_diff_tab(filtered_all_dates, brand_config, language, fair_l4l=fair_l4l)

    with tabs[4]:
        render_sources_and_export_tab(
            snapshot_df=snapshot_df,
            brand_config=brand_config,
            bcom_domains=bcom_domains,
            sister_domains=sister_domains,
            language=language,
            region_code=region_code,
            battle_df=battle_df,
            queue_df=queue_df,
            proof_mat=proof_mat,
            pushback_df=pushback_df,
            diff_res=diff_res,
            audit=audit,
        )


if __name__ == "__main__":
    main()
