"""Tab 1: Pre-Flight Coverage Audit & Pass 2 Free-Flow Brand Discovery Editor."""
from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st


def render_coverage_tab(
    audit: Dict[str, Any],
    discovered_brands_df: pd.DataFrame,
    region_code: str,
) -> pd.DataFrame:
    """Render Coverage & Data Health Audit + interactive free-flow brand review table."""
    st.subheader("1. Pre-Flight Coverage & Data Health Audit")
    st.caption(
        "Runs automatically before any chart or KPI so missing responses, prompt-set churn, "
        "duplicates, and model upgrades never silently skew client QBR numbers."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Raw Rows", f"{audit['total_rows']:,}")
    c2.metric("Valid Unique Rows", f"{audit['valid_unique_rows']:,}")
    c3.metric(
        "Missing / Error Rows",
        f"{audit['error_rows']:,}",
        delta=f"{round(audit['error_rows'] / max(audit['total_rows'], 1) * 100, 1)}% of raw",
        delta_color="inverse",
    )
    c4.metric("Duplicate Rows", f"{audit['dup_rows']:,}")
    c5.metric(
        "Prompts in ALL Runs",
        f"{audit['common_all_runs']:,}",
        help="Prompts present across every single run date in this upload.",
    )

    # Warnings for critical issues
    if audit["error_rows"] > 0:
        st.warning(
            f"Detected **{audit['error_rows']:,}** rows with `'No Response'`, empty text, or technical platform errors. "
            "Check the heatmap below—exclusion is controlled in the sidebar Hygiene panel."
        )
    if not audit["topic_typos"].empty:
        st.info(
            f"Detected **{len(audit['topic_typos'])}** near-duplicate Topic naming variant(s) "
            "(e.g., singular/plural typos). Auto-merge is enabled in the sidebar."
        )

    # Run-by-run prompt churn table
    st.markdown("#### Run-by-Run Prompt Universe & Churn")
    st.dataframe(audit["run_summary"], width="stretch", hide_index=True)

    # Platform coverage & completion rate heatmap
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### Valid Response Completion Rate (%) by Date x Platform")
        pct_mat = audit["matrix_valid_pct"]
        if not pct_mat.empty:
            fig = px.imshow(
                pct_mat,
                text_auto=True,
                color_continuous_scale=["#FEE4E2", "#FEF0C7", "#D1FADF"],
                zmin=0,
                zmax=100,
                aspect="auto",
            )
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")

    with col_r:
        st.markdown("#### Missing / Error Rows by Date x Platform")
        err_mat = audit["matrix_errors"]
        if not err_mat.empty:
            st.dataframe(err_mat, width="stretch")
        if not audit["error_breakdown"].empty:
            with st.expander("View Error Breakdown by Reason"):
                st.dataframe(audit["error_breakdown"], width="stretch", hide_index=True)

    # Model switches, Duplicates, Topic typos
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("#### Model Version Upgrades Detected Across Runs")
        if not audit["model_switches"].empty:
            st.dataframe(audit["model_switches"], width="stretch", hide_index=True)
        else:
            st.success("No underlying Model version changes detected across the uploaded dates.")

    with col_m2:
        st.markdown("#### Duplicates & Near-Duplicate Topic Names")
        if not audit["dup_details"].empty:
            with st.expander(f"View {len(audit['dup_details'])} Duplicated Prompt Entries"):
                st.dataframe(audit["dup_details"], width="stretch", hide_index=True)
        else:
            st.success("Zero duplicate (Date + Platform + Prompt) rows found.")

        if not audit["topic_typos"].empty:
            st.dataframe(audit["topic_typos"], width="stretch", hide_index=True)

    st.divider()

    # Pass 2: Free-Flow Brand Discovery Review
    st.subheader("2. Free-Flow Brand Discovery (Auto-Extracted From Your File)")
    st.markdown(
        "Instead of hardcoding regional competitor lists, the tool scanned your uploaded responses "
        "to surface the brands LLMs actually talk about in this market. **Review, untick any non-brand noise, "
        "add missing brands, or load a saved brand JSON below.**"
    )

    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        uploaded_brand_json = st.file_uploader(
            "Optional: Load previously saved Brand List (.json) for this market",
            type=["json"],
            key=f"brand_json_upload_{region_code}",
        )
    if uploaded_brand_json is not None:
        try:
            loaded_records = json.loads(uploaded_brand_json.getvalue().decode("utf-8"))
            if isinstance(loaded_records, list) and loaded_records:
                discovered_brands_df = pd.DataFrame(loaded_records)
                st.success(f"Loaded {len(discovered_brands_df)} brand entries from JSON.")
        except Exception as exc:
            st.error(f"Could not parse brand JSON: {exc}")

    edited_df = st.data_editor(
        discovered_brands_df,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key=f"brand_editor_{region_code}",
        column_config={
            "Include": st.column_config.CheckboxColumn("Track", default=True),
            "Brand": st.column_config.TextColumn("Canonical Brand Name", required=True),
            "Role": st.column_config.SelectboxColumn(
                "Role",
                options=["Own Brand", "Sister / Global Brand", "Competitor"],
                default="Competitor",
            ),
            "Aliases (| separated)": st.column_config.TextColumn(
                "Aliases (| separated)",
                help="Optional spelling variants separated by | (e.g. Mercadona | Deliplus)",
            ),
            "Structural Hits": st.column_config.NumberColumn("List/Heading Hits", disabled=True),
            "Total Row Mentions": st.column_config.NumberColumn("Total Rows Mentioned", disabled=True),
        },
    )

    with col_u2:
        st.download_button(
            label="Save Verified Brand List (.json)",
            data=edited_df.to_json(orient="records", indent=2, force_ascii=False).encode("utf-8"),
            file_name=f"verified_brands_{region_code}.json",
            mime="application/json",
            width="stretch",
        )

    return edited_df
