"""Tab 5: Data Health, Brands & Export — Client QBR Excel Pack, Plain-English Data Check & Brand Editor."""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from core.exporter import build_client_qbr_excel
from core.narrative import highlight_response_html


def _call_gemini(api_key: str, model_name: str, prompt_text: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    payload = {"contents": [{"parts": [{"text": prompt_text}]}], "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1200}}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts) or "No text returned."


def render_brand_reviewer_section(discovered_df: pd.DataFrame, region_code: str) -> pd.DataFrame:
    """Interactive free-flow brand list review (runs inside Tab 5)."""
    st.markdown("#### Brands Tracked (Auto-Discovered From Your File)")
    st.caption(
        "We scanned your uploaded answers automatically—no hardcoded regional lists. "
        "Untick any non-brand word, add missing competitors, or load a saved JSON below."
    )
    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        up_json = st.file_uploader("Load saved Brand List (.json)", type=["json"], key=f"load_b_{region_code}")
    if up_json is not None:
        try:
            loaded = json.loads(up_json.getvalue().decode("utf-8"))
            if isinstance(loaded, list) and loaded:
                discovered_df = pd.DataFrame(loaded)
                st.success(f"Loaded {len(discovered_df)} brands.")
        except Exception as exc:
            st.error(f"Could not read JSON: {exc}")

    edited = st.data_editor(
        discovered_df,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key=f"edit_b_{region_code}",
        column_config={
            "Include": st.column_config.CheckboxColumn("Track", default=True),
            "Brand": st.column_config.TextColumn("Brand Name", required=True),
            "Role": st.column_config.SelectboxColumn("Type", options=["Own Brand", "Sister / Global Brand", "Competitor"], default="Competitor"),
            "Aliases (| separated)": st.column_config.TextColumn("Other Spellings (| separated)"),
            "Structural Hits": st.column_config.NumberColumn("List Hits", disabled=True),
            "Total Row Mentions": st.column_config.NumberColumn("Answers Found In", disabled=True),
        },
    )
    with col_u2:
        st.download_button(
            "Save Verified Brand List (.json)",
            data=edited.to_json(orient="records", indent=2, force_ascii=False).encode("utf-8"),
            file_name=f"brands_{region_code}.json",
            mime="application/json",
            width="stretch",
        )
    return edited


def render_setup_rest(
    filtered_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str,
    region_code: str,
    audit: Dict[str, Any],
    kpis: Dict[str, Any],
    plat_df: pd.DataFrame,
    topic_df: pd.DataFrame,
    lanes_df: pd.DataFrame,
    brand_benchmark: pd.DataFrame,
    comention_df: pd.DataFrame,
    citations_res: Dict[str, Any],
    run_comp: Optional[Dict[str, Any]],
) -> None:
    """Render 1-Click QBR Export, Simple Data Health Check, Quote Search, and optional BYOK Slide Writer."""
    own_brand = brand_config["own_brand"]

    # 1. One-Click Client QBR Excel Download
    st.markdown("#### Download Client QBR Excel Pack")
    st.caption("Clean, formatted multi-sheet Excel report ready to paste straight into client slides.")
    if st.button("Prepare Client QBR Excel Report (.xlsx)", type="primary"):
        with st.spinner("Building Excel pack..."):
            xbytes = build_client_qbr_excel(
                kpis=kpis,
                platform_df=plat_df,
                topic_df=topic_df,
                lanes_df=lanes_df,
                brand_benchmark=brand_benchmark,
                comention_df=comention_df,
                citations_res=citations_res,
                audit=audit,
                run_comp=run_comp,
                tagged_df=filtered_df,
            )
        st.download_button(
            f"Download {region_code}_{own_brand}_Client_GEO_Report.xlsx",
            data=xbytes,
            file_name=f"{region_code}_{own_brand}_Client_GEO_Report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    st.divider()

    # 2. Plain-English Data Health Check (Solves missing responses, duplicates, prompt churn up front)
    st.markdown("#### Data Health & Coverage Check")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows Uploaded", f"{audit['total_rows']:,}")
    c2.metric("Clean Answers Used", f"{audit['valid_unique_rows']:,}")
    c3.metric("Blank / Failed Answers Caught", f"{audit['error_rows']:,}")
    c4.metric("Duplicates Caught", f"{audit['dup_rows']:,}")

    if audit["error_rows"] > 0:
        st.info(
            f"Automatically caught **{audit['error_rows']:,}** blank or `'No Response'` rows so temporary AI outages "
            "don't make your brand look like it dropped."
        )
    if not audit["topic_typos"].empty:
        st.info(f"Automatically merged **{len(audit['topic_typos'])}** minor Topic spelling variant(s).")

    with st.expander("View Full Coverage Tables (Run Churn, Platform Completion %, Model Updates)"):
        st.markdown("**Questions per Run Date (Added / Dropped Tracking)**")
        st.dataframe(audit["run_summary"], width="stretch", hide_index=True)

        st.markdown("**Valid Completion Rate (%) by Date × AI Platform**")
        fig_m = px.imshow(
            audit["matrix_valid_pct"],
            text_auto=True,
            color_continuous_scale=["#FEE4E2", "#FEF0C7", "#D1FADF"],
            zmin=0,
            zmax=100,
            aspect="auto",
        )
        fig_m.update_layout(height=300, coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_m, width="stretch")

        if not audit["model_switches"].empty:
            st.markdown("**AI Model Updates Detected**")
            st.dataframe(audit["model_switches"], width="stretch", hide_index=True)

    st.divider()

    # 3. Search Any Quote + Optional BYOK Slide Writer
    with st.expander("Search Specific Questions or Draft AI Slide Bullets (Optional)"):
        kw = st.text_input("Search keyword in any question or AI answer:", placeholder="e.g. lotion, overnight, price...", key="s_kw")
        sub = filtered_df
        if kw.strip():
            sub = sub[
                sub["Prompt"].str.contains(kw, case=False, na=False)
                | sub["Prompt (English)"].str.contains(kw, case=False, na=False)
                | sub["clean_body"].str.contains(kw, case=False, na=False)
            ]
        sub = sub.reset_index(drop=True)
        st.caption(f"Matched {len(sub):,} answers.")
        if not sub.empty:
            lbls = [f"{i+1} | {r['Date_str']} | {r['AI Platform']} | {r['Prompt (English)'][:90]}" for i, r in sub.head(100).iterrows()]
            pk = st.selectbox("Open answer:", range(len(lbls)), format_func=lambda i: lbls[i], key="s_pk")
            rec = sub.iloc[pk]
            st.markdown(f"**Question:** {rec['Prompt (English)']}")
            st.markdown(highlight_response_html(rec["clean_body"], brand_config, language), unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("**Optional: Draft 5 Client Slide Bullets (Uses Your Own Free Gemini API Key)**")
            akey = st.text_input("Gemini API Key (kept in memory only)", type="password", key="s_akey")
            mdl = st.text_input("Model", value="gemini-2.5-flash", key="s_mdl")
            if st.button("Draft 5 Client-Friendly Bullets", key="s_go") and akey.strip():
                ex = "\n---\n".join(
                    f"[{i+1}] {r['Date_str']} | {r['AI Platform']} | {r['Topic']} | Tone: {r['own_stance']}\nQ: {r['Prompt (English)']}\n{r['clean_body'][:550]}"
                    for i, r in sub.head(15).iterrows()
                )
                prompt = (
                    f"Write 5 clear, non-technical executive slide bullets for a brand manager at {own_brand} ({region_code}). "
                    "Cover: (1) What's happening, (2) Why AI frames us this way, (3) Competitor threat, and (4) Concrete next steps. "
                    f"Cite [1], [2], etc. for traceability.\n\n{ex}"
                )
                with st.spinner("Drafting slide bullets..."):
                    try:
                        st.markdown(_call_gemini(akey.strip(), mdl.strip(), prompt))
                    except Exception as exc:
                        st.error(f"API error: {exc}")
