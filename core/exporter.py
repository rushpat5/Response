"""Client-ready multi-sheet QBR Excel (.xlsx) workbook generator."""
from __future__ import annotations

import io
from typing import Any, Dict, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows

HEADER_FILL = PatternFill(start_color="003A70", end_color="003A70", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
GREEN_FILL = PatternFill(start_color="D1FADF", end_color="D1FADF", fill_type="solid")
AMBER_FILL = PatternFill(start_color="FEF0C7", end_color="FEF0C7", fill_type="solid")
RED_FILL = PatternFill(start_color="FEE4E2", end_color="FEE4E2", fill_type="solid")


def _write_sheet(wb: Workbook, title: str, df: pd.DataFrame, status_col: Optional[str] = None) -> None:
    ws = wb.create_sheet(title=title[:31])
    if df is None or df.empty:
        ws.append(["No data available for this selection."])
        return

    clean_df = df.copy()
    for col in clean_df.columns:
        if pd.api.types.is_datetime64_any_dtype(clean_df[col]):
            clean_df[col] = clean_df[col].astype(str)

    for r_idx, row in enumerate(dataframe_to_rows(clean_df, index=False, header=True), start=1):
        ws.append(row)
        if r_idx == 1:
            for cell in ws[1]:
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    ws.freeze_panes = "A2"
    if status_col and status_col in clean_df.columns:
        c_i = list(clean_df.columns).index(status_col) + 1
        for r_idx in range(2, ws.max_row + 1):
            v = str(ws.cell(row=r_idx, column=c_i).value or "")
            if "Strong" in v:
                ws.cell(row=r_idx, column=c_i).fill = GREEN_FILL
            elif "Moderate" in v:
                ws.cell(row=r_idx, column=c_i).fill = AMBER_FILL
            elif "Needs Attention" in v:
                ws.cell(row=r_idx, column=c_i).fill = RED_FILL

    for col_cells in ws.columns:
        max_len = max((min(len(str(c.value or "")), 52) for c in col_cells[:200]), default=12)
        ws.column_dimensions[col_cells[0].column_letter].width = max(13, max_len + 3)


def build_client_qbr_excel(
    kpis: Dict[str, Any],
    platform_df: pd.DataFrame,
    topic_df: pd.DataFrame,
    lanes_df: pd.DataFrame,
    brand_benchmark: pd.DataFrame,
    comention_df: pd.DataFrame,
    citations_res: Dict[str, Any],
    audit: Dict[str, Any],
    run_comp: Optional[Dict[str, Any]],
    tagged_df: pd.DataFrame,
) -> bytes:
    wb = Workbook()
    wb.remove(wb.active)

    # 1. Executive Scorecard
    kpi_rows = [
        {"Metric": "AI Visibility (Presence %)", "Value": f"{kpis['presence']['value']}%", "Status": kpis["presence"]["status"][0], "Goal": kpis["presence"]["target"]},
        {"Metric": "Share of Brand Voice (%)", "Value": f"{kpis['brand_sov']['value']}%", "Status": kpis["brand_sov"]["status"][0], "Goal": kpis["brand_sov"]["target"]},
        {"Metric": "Named First (% of Mentions)", "Value": f"{kpis['pos1']['value']}%", "Status": kpis["pos1"]["status"][0], "Goal": kpis["pos1"]["target"]},
        {"Metric": "Avg Order Named", "Value": kpis["avg_pos"]["value"], "Status": kpis["avg_pos"]["status"][0], "Goal": kpis["avg_pos"]["target"]},
        {"Metric": "Recommended When Mentioned (%)", "Value": f"{kpis['rec_when_mentioned']}%", "Status": "Benchmark", "Goal": "Higher is better"},
        {"Metric": "Brand Website Citation Share (%)", "Value": f"{kpis['citation_sov']['value']}%", "Status": kpis["citation_sov"]["status"][0], "Goal": kpis["citation_sov"]["target"]},
        {"Metric": "Brand Favorability Proxy (%)", "Value": f"{kpis['favorability']['value']}%", "Status": kpis["favorability"]["status"][0], "Goal": kpis["favorability"]["target"]},
        {"Metric": "Concerns / Caveats Raised (%)", "Value": f"{kpis['cautious_pct']}%", "Status": "Monitor", "Goal": "Lower is better"},
    ] if kpis else []
    _write_sheet(wb, "1_Executive_Scorecard", pd.DataFrame(kpi_rows), status_col="Status")
    _write_sheet(wb, "2_By_AI_Platform", platform_df)
    _write_sheet(wb, "3_By_Topic", topic_df)
    _write_sheet(wb, "4_Competitor_Lanes", lanes_df)
    _write_sheet(wb, "5_All_Brands_Detail", brand_benchmark)
    _write_sheet(wb, "6_Competitor_CoMentions", comention_df)
    if run_comp and isinstance(run_comp.get("platform_shift"), pd.DataFrame):
        _write_sheet(wb, "7_Run_Comparison_Fair", run_comp["platform_shift"])
    _write_sheet(wb, "8_Top_Websites_Cited", citations_res.get("domain_summary", pd.DataFrame()).head(150))
    _write_sheet(wb, "9_3PP_Article_Pitches", citations_res.get("third_party_opportunities", pd.DataFrame()))
    _write_sheet(wb, "10_Data_Health_Audit", audit.get("run_summary", pd.DataFrame()))

    exp_cols = [
        c for c in [
            "Date_str", "Country", "Topic", "Sub-topic", "Branded / Non-Branded",
            "AI Platform", "Model", "Prompt (English)", "own_present", "own_position",
            "own_stance", "response_archetype", "first_brand", "brands_found", "word_count",
        ]
        if c in tagged_df.columns
    ]
    _write_sheet(wb, "11_Auditable_Rows", tagged_df[exp_cols].head(25000))

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
