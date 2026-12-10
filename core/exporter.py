"""Multi-sheet formatted QBR Excel (.xlsx) workbook generator."""
from __future__ import annotations

import io
from typing import Any, Dict, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows

HEADER_FILL = PatternFill(start_color="003A70", end_color="003A70", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
RAG_GREEN = PatternFill(start_color="D1FADF", end_color="D1FADF", fill_type="solid")
RAG_AMBER = PatternFill(start_color="FEF0C7", end_color="FEF0C7", fill_type="solid")
RAG_RED = PatternFill(start_color="FEE4E2", end_color="FEE4E2", fill_type="solid")


def _write_sheet(wb: Workbook, title: str, df: pd.DataFrame, rag_col: Optional[str] = None) -> None:
    ws = wb.create_sheet(title=title[:31])
    if df is None or df.empty:
        ws.append(["No data available for this selection."])
        return

    clean_df = df.copy()
    # Prevent openpyxl formula injection / unsupported types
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

    # Optional RAG cell highlighting
    if rag_col and rag_col in clean_df.columns:
        col_i = list(clean_df.columns).index(rag_col) + 1
        for r_idx in range(2, ws.max_row + 1):
            val = str(ws.cell(row=r_idx, column=col_i).value or "")
            if "Green" in val:
                ws.cell(row=r_idx, column=col_i).fill = RAG_GREEN
            elif "Amber" in val:
                ws.cell(row=r_idx, column=col_i).fill = RAG_AMBER
            elif "Red" in val:
                ws.cell(row=r_idx, column=col_i).fill = RAG_RED

    # Sensible auto column widths
    for col_cells in ws.columns:
        max_len = 0
        col_letter = col_cells[0].column_letter
        for cell in col_cells[:200]:
            v = str(cell.value or "")
            max_len = max(max_len, min(len(v), 55))
        ws.column_dimensions[col_letter].width = max(12, max_len + 3)


def build_qbr_excel_bytes(
    coverage_audit: Dict[str, Any],
    rag_kpis: Dict[str, Any],
    brand_benchmark: pd.DataFrame,
    narrative_matrix: pd.DataFrame,
    archetype_df: pd.DataFrame,
    comention_df: pd.DataFrame,
    citations_result: Dict[str, Any],
    drift_result: Optional[Dict[str, Any]],
    tagged_df: pd.DataFrame,
) -> bytes:
    """Create a client-ready multi-sheet QBR Excel workbook in memory."""
    wb = Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    # 1. KPI Scorecard RAG
    kpi_rows = []
    for k, v in rag_kpis.items():
        if isinstance(v, dict):
            kpi_rows.append({
                "Metric": k,
                "Value": v.get("value"),
                "Status (RAG)": v.get("rag"),
                "Benchmark / Target": v.get("target"),
            })
    _write_sheet(wb, "KPI_Scorecard_RAG", pd.DataFrame(kpi_rows), rag_col="Status (RAG)")

    # 2. Coverage Audit
    _write_sheet(wb, "Coverage_Audit", coverage_audit.get("run_summary", pd.DataFrame()))

    # 3. Brand Narrative Framing Matrix
    _write_sheet(wb, "Brand_Narrative_Matrix", narrative_matrix)

    # 4. Brand Benchmark (Presence / SOV / Position / Stance)
    _write_sheet(wb, "Brand_Benchmark", brand_benchmark)

    # 5. Response Archetypes
    _write_sheet(wb, "Response_Archetypes", archetype_df)

    # 6. Run-over-Run Behavior Drift (if available)
    if drift_result and isinstance(drift_result.get("platform_shift"), pd.DataFrame):
        _write_sheet(wb, "Behavior_Drift_L4L", drift_result["platform_shift"])

    # 7. Competitor Co-Mentions
    _write_sheet(wb, "Competitor_CoMentions", comention_df)

    # 8. Citations & 3PP Outreach Targets
    _write_sheet(wb, "Citations_Domains", citations_result.get("domain_summary", pd.DataFrame()).head(200))
    _write_sheet(wb, "3PP_Outreach_Targets", citations_result.get("third_party_opportunities", pd.DataFrame()))
    _write_sheet(wb, "3PP_Caution_Sources", citations_result.get("caution_sources", pd.DataFrame()))

    # 9. Tagged Raw Rows (traceable evidence, truncate very long body for Excel cell limits)
    export_cols = [
        c for c in [
            "Date_str", "Country", "Topic", "Sub-topic", "Search Intent",
            "Branded / Non-Branded", "AI Platform", "Model", "Prompt", "Prompt (English)",
            "own_present", "own_position", "own_pos1", "own_stance", "own_sentiment",
            "response_archetype", "first_brand", "brands_found", "recommended_brands",
            "word_count", "has_table", "has_hedging", "has_verdict",
        ]
        if c in tagged_df.columns
    ]
    _write_sheet(wb, "Tagged_Rows", tagged_df[export_cols].head(25000))

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
