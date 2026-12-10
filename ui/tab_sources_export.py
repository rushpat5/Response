"""Tab 5: Source Forensics (Kingmakers vs. Blockers), Free-Flow Brand Reviewer, Hygiene & Export."""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from core.exporter import build_forensics_excel
from core.forensics import build_kingmaker_blocker_sources, highlight_forensic_html
from ui.charts import style_figure
from ui.styles import PLOTLY_CONFIG, render_kpi_card, render_section_header


def _call_gemini(api_key: str, model_name: str, prompt_text: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    payload = {"contents": [{"parts": [{"text": prompt_text}]}], "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1500}}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts) or "No text returned."


def render_brand_drawer(discovered_df: pd.DataFrame, region_code: str) -> pd.DataFrame:
    with st.expander("Manage Auto-Discovered Brands (Optional — Already Cleaned)", expanded=False):
        st.caption("Brands are auto-discovered from your uploaded text with zero hardcoded competitor lists. Untick or add brands here if needed.")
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
                "Structural Hits": st.column_config.NumberColumn("List Hits", disabled=True),
                "Total Row Mentions": st.column_config.NumberColumn("Answers Found In", disabled=True),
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


def render_sources_and_export_tab(
    snapshot_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    bcom_domains: list[str],
    sister_domains: list[str],
    language: str,
    region_code: str,
    battle_df: pd.DataFrame,
    queue_df: pd.DataFrame,
    proof_mat: pd.DataFrame,
    pushback_df: pd.DataFrame,
    diff_res: Optional[Dict[str, Any]],
    audit: Dict[str, Any],
) -> None:
    own_brand = brand_config["own_brand"]
    nb_df = snapshot_df[snapshot_df["Branded / Non-Branded"] == "Non-Branded"]
    comps = [b for b, r in brand_config["role_map"].items() if r == "Competitor"]

    src_res = build_kingmaker_blocker_sources(nb_df, bcom_domains, sister_domains, comps, min_nb_rows=4)
    blockers = src_res["blockers"]
    kingmakers = src_res["kingmakers"]
    blocker_urls = src_res["blocker_urls"]

    # 1. Kingmaker vs. Blocker 3PP Sites
    with st.container(border=True):
        render_section_header(
            "Kingmaker vs. Blocker Websites (Non-Branded 3PP Intelligence)",
            f"Shows which external sites help {own_brand} win when AI cites them — vs. which gatekeeper sites cause competitor shutouts",
        )
        cl, cr = st.columns(2, gap="medium")
        with cl:
            st.markdown("##### Blocker / Gatekeeper Sites (Lowest Win Rate)")
            if blockers.empty:
                st.info("No recurring blocker 3PP domains in this selection.")
            else:
                st.dataframe(blockers.head(12), width="stretch", hide_index=True)
        with cr:
            st.markdown("##### Kingmaker Sites (Highest Win Rate)")
            if kingmakers.empty:
                st.info("No recurring kingmaker 3PP domains in this selection.")
            else:
                st.dataframe(kingmakers.head(12), width="stretch", hide_index=True)

        if not blocker_urls.empty:
            st.markdown("##### Exact Blocker Article URLs to Pitch / Update")
            st.dataframe(
                blocker_urls.head(20),
                width="stretch",
                hide_index=True,
                column_config={"URL": st.column_config.LinkColumn("Article URL")},
            )

        # URL-to-Answer Lookup
        all_doms = sorted(set(blockers["Domain"].tolist() if not blockers.empty else []) | set(kingmakers["Domain"].tolist() if not kingmakers.empty else []))
        if all_doms:
            st.markdown("##### Inspect AI Answers Citing a Specific Website")
            pick_d = st.selectbox("Pick a domain:", all_doms, key="dom_lookup")
            matching = nb_df[nb_df["cited_domains"].str.contains(pick_d, case=False, na=False)].reset_index(drop=True)
            if not matching.empty:
                lbls = [f"[{r['AI Platform']} • {r['outcome']}] {r['Prompt (English)'][:95]}" for _, r in matching.head(60).iterrows()]
                pk = st.selectbox("Pick answer:", range(len(lbls)), format_func=lambda i: lbls[i], key="dom_ans")
                rec = matching.iloc[pk]
                st.markdown(highlight_forensic_html(rec["clean_body"], brand_config, language), unsafe_allow_html=True)

    st.write("")

    # 2. Export Deep-Dive Workbook + Optional BYOK Qualitative Analyst
    col_e1, col_e2 = st.columns(2, gap="medium")
    with col_e1:
        with st.container(border=True):
            render_section_header("Export Response Forensics Workbook (.xlsx)", "10 diagnostic sheets: Shutouts, Split Prompts, Proof Points, Pushback Quotes, Blockers & Diffs")
            if st.button("Build Forensic Excel Pack (.xlsx)", type="primary"):
                with st.spinner("Generating 10-sheet forensic workbook..."):
                    xbytes = build_forensics_excel(
                        battleground_df=battle_df,
                        queue_df=queue_df,
                        proof_matrix_df=proof_mat,
                        pushback_df=pushback_df,
                        kingmakers_df=kingmakers,
                        blockers_df=blockers,
                        blocker_urls_df=blocker_urls,
                        diff_res=diff_res,
                        audit=audit,
                    )
                st.download_button(
                    f"Download {region_code}_{own_brand}_Response_Forensics.xlsx",
                    data=xbytes,
                    file_name=f"{region_code}_{own_brand}_Response_Forensics.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

    with col_e2:
        with st.container(border=True):
            render_section_header("Optional: AI Qualitative Deep-Dive Memo (BYOK)", "Feeds your top shutout & pushback answers into your own free Gemini API key to write a sharp action brief")
            akey = st.text_input("Gemini API Key (in-memory only)", type="password", key="byok_k")
            mdl = st.text_input("Model", value="gemini-2.5-flash", key="byok_m")
            if st.button("Generate Diagnostic Action Memo", key="byok_run") and akey.strip():
                # Sample highest-signal answers: shutouts + pushbacks
                sig_rows = pd.concat([
                    snapshot_df[snapshot_df["outcome"] == "Shutout (Competitors Only)"].head(10),
                    snapshot_df[snapshot_df["has_skepticism"]].head(8),
                ]).drop_duplicates(subset=["Prompt_Key", "AI Platform"]).head(18)
                ex = "\n---\n".join(
                    f"[{i+1}] {r['AI Platform']} | {r['Topic']} / {r['Sub-topic']} | {r['outcome']} | Sources: {r['cited_domains'][:100]}\nQ: {r['Prompt (English)']}\n{r['clean_body'][:600]}"
                    for i, (_, r) in enumerate(sig_rows.iterrows())
                )
                prompt = (
                    f"You are a senior GEO strategist auditing raw AI responses for {own_brand} ({region_code}). "
                    "Do NOT summarize generic visibility stats. Write a razor-sharp diagnostic memo covering: "
                    "(1) Exact reasons/claims competitors win shutout answers, (2) Why AI pushes back on our claims, "
                    "(3) Exact B.com content & 3PP PR fixes needed. Cite excerpt numbers like [2], [5].\n\n" + ex
                )
                with st.spinner("Writing diagnostic memo..."):
                    try:
                        st.markdown(_call_gemini(akey.strip(), mdl.strip(), prompt))
                    except Exception as exc:
                        st.error(f"API error: {exc}")

    st.write("")

    # 3. Data Hygiene & Coverage Check (tucked cleanly at bottom)
    with st.expander("Data Hygiene & Coverage Audit (Missing Answers, Duplicates & Run Churn)"):
        c1, c2, c3, c4 = st.columns(4, gap="small")
        with c1:
            render_kpi_card("Raw Rows", f"{audit['total_rows']:,}", "Uploaded", "blue", "Total raw rows")
        with c2:
            render_kpi_card("Clean Answers", f"{audit['valid_unique_rows']:,}", "Used", "green", "Valid unique rows")
        with c3:
            render_kpi_card("Failed / Blank", f"{audit['error_rows']:,}", "Excluded" if audit["error_rows"] else "Clean", "amber" if audit["error_rows"] else "green", "'No Response' / errors")
        with c4:
            render_kpi_card("Duplicates", f"{audit['dup_rows']:,}", "Cleaned" if audit["dup_rows"] else "Clean", "amber" if audit["dup_rows"] else "green", "Duplicate rows")
        st.write("")
        st.dataframe(audit["run_summary"], width="stretch", hide_index=True)
        fig_m = px.imshow(audit["matrix_valid_pct"], text_auto=True, color_continuous_scale=["#FEE2E2", "#FEF3C7", "#DCFCE7"], zmin=0, zmax=100, aspect="auto")
        fig_m = style_figure(fig_m, height=280)
        fig_m.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_m, width="stretch", config=PLOTLY_CONFIG)
