"""Tab 6: Traceable Verbatim Evidence Inspector, Optional BYOK AI Readout & QBR Excel Export."""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from core.exporter import build_qbr_excel_bytes
from core.narrative import highlight_response_html


def _call_gemini_readout(api_key: str, model_name: str, prompt_text: str) -> str:
    """Zero-dependency HTTPS call to Gemini REST API (100% opt-in BYOK)."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates", [])
    if not candidates:
        return "No response returned by API."
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts)


def render_evidence_tab(
    filtered_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str,
    region_code: str,
    coverage_audit: Dict[str, Any],
    rag_kpis: Dict[str, Any],
    brand_benchmark: pd.DataFrame,
    narrative_matrix: pd.DataFrame,
    archetype_df: pd.DataFrame,
    comention_df: pd.DataFrame,
    citations_res: Dict[str, Any],
    drift_res: Optional[Dict[str, Any]],
) -> None:
    """Render searchable verbatim response inspector, optional BYOK executive readout, and Excel export."""
    own_brand = brand_config["own_brand"]

    # 1. One-Click QBR Excel Pack Export
    st.subheader("1. One-Click QBR Excel Pack Export")
    st.caption(
        "Downloads a multi-sheet formatted Excel workbook containing Coverage Audit, RAG KPI Scorecard, "
        "Brand Narrative Matrix, Response Archetypes, L4L Drift, Co-Mentions, 3PP Targets, and Tagged Raw Rows."
    )

    if st.button("Generate Multi-Sheet QBR Excel Pack (.xlsx)", type="primary"):
        with st.spinner("Building formatted QBR workbook..."):
            xlsx_bytes = build_qbr_excel_bytes(
                coverage_audit=coverage_audit,
                rag_kpis=rag_kpis,
                brand_benchmark=brand_benchmark,
                narrative_matrix=narrative_matrix,
                archetype_df=archetype_df,
                comention_df=comention_df,
                citations_result=citations_res,
                drift_result=drift_res,
                tagged_df=filtered_df,
            )
        st.download_button(
            label=f"Download {region_code}_{own_brand}_GEO_QBR_Pack.xlsx",
            data=xlsx_bytes,
            file_name=f"{region_code}_{own_brand}_GEO_QBR_Pack.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    st.divider()

    # 2. Traceable Verbatim Evidence Inspector
    st.subheader("2. Traceable Verbatim Evidence Inspector (Client Q&A)")
    if filtered_df.empty:
        st.info("No rows match current filters.")
        return

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        kw = st.text_input("Search keyword in Prompt or Response", placeholder="e.g. lotion, OCU, Pingo...", key="ev_kw")
    with col2:
        stance_opts = ["All Stances"] + sorted(filtered_df["own_stance"].unique().tolist())
        sel_stance = st.selectbox("Own Brand Stance", stance_opts, key="ev_stance")
    with col3:
        arch_opts = ["All Archetypes"] + sorted(filtered_df["response_archetype"].unique().tolist())
        sel_arch = st.selectbox("Response Archetype", arch_opts, key="ev_arch")
    with col4:
        brand_opts = ["Any Brand"] + sorted(brand_config["brands_map"].keys())
        sel_brand = st.selectbox("Must Mention Brand", brand_opts, key="ev_brand")

    ev_df = filtered_df.copy()
    if kw.strip():
        mask = (
            ev_df["Prompt"].str.contains(kw, case=False, na=False)
            | ev_df["Prompt (English)"].str.contains(kw, case=False, na=False)
            | ev_df["clean_body"].str.contains(kw, case=False, na=False)
        )
        ev_df = ev_df[mask]
    if sel_stance != "All Stances":
        ev_df = ev_df[ev_df["own_stance"] == sel_stance]
    if sel_arch != "All Archetypes":
        ev_df = ev_df[ev_df["response_archetype"] == sel_arch]
    if sel_brand != "Any Brand":
        ev_df = ev_df[ev_df["brands_found"].str.contains(sel_brand, case=False, na=False)]

    st.caption(f"Matched **{len(ev_df):,}** verbatim rows.")
    if ev_df.empty:
        return

    show_cols = [
        "Date_str", "AI Platform", "Model", "Topic", "Branded / Non-Branded",
        "own_stance", "own_position", "first_brand", "response_archetype", "Prompt (English)",
    ]
    st.dataframe(ev_df[show_cols].head(300), width="stretch", hide_index=True)

    ev_reset = ev_df.reset_index(drop=True)
    row_labels = [
        f"Row {i+1} | {r['Date_str']} | {r['AI Platform']} | {r['own_stance']} | {r['Prompt (English)'][:95]}"
        for i, r in ev_reset.head(200).iterrows()
    ]
    pick = st.selectbox("Inspect full highlighted AI response:", range(len(row_labels)), format_func=lambda i: row_labels[i], key="ev_pick")
    rec = ev_reset.iloc[pick]

    st.markdown(f"**Prompt (English):** {rec['Prompt (English)']}")
    if rec["Prompt"] != rec["Prompt (English)"]:
        st.caption(f"**Local Prompt:** {rec['Prompt']}")
    st.caption(
        f"Date: `{rec['Date_str']}` | Platform: `{rec['AI Platform']}` (`{rec['Model']}`) | "
        f"Topic: `{rec['Topic']} / {rec['Sub-topic']}` | Intent: `{rec['Search Intent']}` | "
        f"Brands Found: `{rec['brands_found'] or 'None'}`"
    )
    st.caption("Legend: Green = Own Brand | Amber = Competitor | Blue underline = Recommendation | Red underline = Caveat/Caution")
    st.markdown(highlight_response_html(rec["clean_body"], brand_config, language), unsafe_allow_html=True)

    if rec["raw_references"]:
        with st.expander("View Raw References Block for This Row"):
            st.text(rec["raw_references"])

    st.divider()

    # 3. Optional Zero-Cost BYOK AI Executive Readout
    with st.expander("Optional: Generate Qualitative Client Slide Readout (BYOK Free-Tier Gemini API)"):
        st.caption(
            "100% optional and disabled by default so client data stays inside your Streamlit session. "
            "If you want an LLM to summarize the exact narrative patterns in up to 25 of your filtered rows above, "
            "enter your own API key below."
        )
        api_key = st.text_input("Gemini API Key (kept in memory only, never saved)", type="password", key="byok_key")
        model_choice = st.text_input("Model ID", value="gemini-2.5-flash", key="byok_model")
        sample_n = st.slider("Number of filtered rows to summarize", 5, 30, 15, key="byok_n")
        if st.button("Draft 5-Bullet Client QBR Readout", key="byok_go"):
            if not api_key.strip():
                st.warning("Enter an API key first.")
            else:
                sample_rows = ev_reset.head(sample_n)
                excerpts = []
                for idx_r, r in sample_rows.iterrows():
                    excerpts.append(
                        f"[{idx_r+1}] {r['Date_str']} | {r['AI Platform']} | {r['Topic']} | {r['Branded / Non-Branded']}\n"
                        f"Prompt: {r['Prompt (English)']}\n"
                        f"Own Brand ({own_brand}) Stance: {r['own_stance']} | Leader: {r['first_brand']}\n"
                        f"Answer Excerpt: {r['clean_body'][:650]}"
                    )
                sys_prompt = (
                    f"You are a senior GEO/SEO strategist preparing a QBR slide for {own_brand} ({region_code}). "
                    "Analyze these verbatim AI responses and produce a sharp 5-bullet client readout covering: "
                    "(1) How AI presents our brand vs competitors, (2) Recurring praise or caveats/friction, "
                    "(3) Notable differences across platforms, and (4) Concrete B.com & 3PP content actions. "
                    "Cite exact excerpt numbers like [3], [7] for traceability.\n\n"
                    + "\n---\n".join(excerpts)
                )
                with st.spinner("Drafting qualitative readout..."):
                    try:
                        out_txt = _call_gemini_readout(api_key.strip(), model_choice.strip(), sys_prompt)
                        st.markdown(out_txt)
                    except Exception as exc:
                        st.error(f"API call failed: {exc}")
