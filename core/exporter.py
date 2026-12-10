"""Research-Backed Response Forensics Excel Pack (.xlsx)."""
from __future__ import annotations

import io
from typing import Any, Dict, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows

HEADER_FILL = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)


def _write(wb: Workbook, name: str, df: Optional[pd.DataFrame]) -> None:
    ws = wb.create_sheet(title=name[:31])
    if df is None or df.empty:
        ws.append(["No data available for current filters."])
        return
    clean = df.copy()
    for c in clean.columns:
        if pd.api.types.is_datetime64_any_dtype(clean[c]):
            clean[c] = clean[c].astype(str)
    for r_i, row in enumerate(dataframe_to_rows(clean, index=False, header=True), 1):
        ws.append(row)
        if r_i == 1:
            for cell in ws[1]:
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    for col in ws.columns:
        mx = max((min(len(str(c.value or "")), 55) for c in col[:200]), default=12)
        ws.column_dimensions[col[0].column_letter].width = max(13, mx + 3)


def build_forensics_excel(
    battleground_df: pd.DataFrame,
    queue_df: pd.DataFrame,
    stability_res: Dict[str, Any],
    proof_matrix_df: pd.DataFrame,
    ghost_res: Dict[str, Any],
    pushback_df: pd.DataFrame,
    engine_dna_res: Dict[str, pd.DataFrame],
    kingmakers_df: pd.DataFrame,
    blockers_df: pd.DataFrame,
    blocker_urls_df: pd.DataFrame,
    diff_res: Optional[Dict[str, Any]],
    audit: Dict[str, Any],
) -> bytes:
    wb = Workbook()
    wb.remove(wb.active)

    # 0. Plain-English Glossary & Notes Sheet (for offline client readers!)
    from core.loader import load_json_config
    gloss_cfg = load_json_config("glossary.json")
    gloss_rows = []
    for sec in gloss_cfg.values():
        for it in sec.get("items", []):
            gloss_rows.append({
                "Section": sec["title"],
                "Term": it["term"],
                "Plain-English Definition": it["definition"],
                "Why It Matters / What To Do": it["action"],
            })
    _write(wb, "0_Glossary_&_Notes", pd.DataFrame(gloss_rows))

    _write(wb, "1_SubTopic_BlindSpots", battleground_df)
    _write(wb, "2_Shutout_&_Split_Prompts", queue_df.drop(columns=["Prompt_Key"], errors="ignore"))
    if stability_res.get("enabled"):
        _write(wb, "3_MultiRun_Stability", stability_res.get("pairs", pd.DataFrame()).drop(columns=["Prompt_Key"], errors="ignore"))
    _write(wb, "4_ProofPoints_Us_vs_Rivals", proof_matrix_df)
    _write(wb, "5_Ghost_Citations_By_Engine", ghost_res.get("by_platform"))
    _write(wb, "6_AI_Pushback_Quotes", pushback_df)
    _write(wb, "7_Engine_Source_DNA", engine_dna_res.get("engine_dna"))
    _write(wb, "8_Blocker_3PP_Sites", blockers_df)
    _write(wb, "9_Kingmaker_3PP_Sites", kingmakers_df)
    _write(wb, "10_Blocker_URLs_To_Pitch", blocker_urls_df)
    _write(wb, "11_Stale_Citations_Pre2024", engine_dna_res.get("stale_urls"))
    if diff_res:
        pd_df = diff_res.get("paired_diffs", pd.DataFrame())
        if not pd_df.empty:
            cols = [c for c in ["AI Platform", "Topic", "Sub-topic", "Branded / Non-Branded", "Shift_Type", "first_brand_A", "first_brand_B", "New Domains Cited", "Domains Dropped", "Word_Delta", "Prompt (English)"] if c in pd_df.columns]
            _write(wb, "12_Before_After_Diffs", pd_df[pd_df["Shift_Type"] != "Unchanged"][cols].head(5000))
    _write(wb, "13_Data_Hygiene_Audit", audit.get("run_summary"))

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
