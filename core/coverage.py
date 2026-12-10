"""Pre-flight coverage audit, data health checks, model drift detection, and L4L engine."""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, List, Tuple

import pandas as pd


def compute_coverage_audit(df: pd.DataFrame) -> Dict[str, Any]:
    """Run comprehensive coverage & hygiene checks before any KPI calculation."""
    total_rows = len(df)
    error_rows = int(df["is_error_or_empty"].sum())
    dup_rows = int(df["is_duplicate"].sum())
    valid_unique_rows = int(((~df["is_error_or_empty"]) & (~df["is_duplicate"])).sum())

    dates = sorted(df["Date_str"].unique().tolist())
    platforms = sorted(df["AI Platform"].unique().tolist())

    # 1. Rows per Date x Platform (all rows)
    matrix_all = pd.crosstab(df["Date_str"], df["AI Platform"]).reindex(index=dates, columns=platforms, fill_value=0)

    # 2. Missing / Error rows per Date x Platform
    err_df = df[df["is_error_or_empty"]]
    if not err_df.empty:
        matrix_errors = pd.crosstab(err_df["Date_str"], err_df["AI Platform"]).reindex(
            index=dates, columns=platforms, fill_value=0
        )
    else:
        matrix_errors = pd.DataFrame(0, index=dates, columns=platforms)

    # 3. Valid completion rate (%) per Date x Platform
    matrix_valid_pct = ((matrix_all - matrix_errors) / matrix_all.replace(0, pd.NA) * 100).fillna(0).round(1)

    # 4. Run-over-run prompt churn summary
    prompt_sets = {d: set(df.loc[df["Date_str"] == d, "Prompt_Key"]) for d in dates}
    run_summary_rows = []
    for idx, d in enumerate(dates):
        g = df[df["Date_str"] == d]
        cur_set = prompt_sets[d]
        if idx == 0:
            common_prev, added_prev, dropped_prev = len(cur_set), 0, 0
        else:
            prev_set = prompt_sets[dates[idx - 1]]
            common_prev = len(cur_set & prev_set)
            added_prev = len(cur_set - prev_set)
            dropped_prev = len(prev_set - cur_set)

        run_summary_rows.append({
            "Run Date": d,
            "Total Rows": len(g),
            "Unique Prompts": len(cur_set),
            "Missing / Error Rows": int(g["is_error_or_empty"].sum()),
            "Duplicate Rows": int(g["is_duplicate"].sum()),
            "Common vs Prev Run": common_prev,
            "Added vs Prev Run": added_prev,
            "Dropped vs Prev Run": dropped_prev,
        })
    run_summary_df = pd.DataFrame(run_summary_rows)

    common_all_runs = len(set.intersection(*prompt_sets.values())) if prompt_sets else 0

    # 5. Duplicate details
    dup_mask_all = df.duplicated(subset=["Date_str", "AI Platform", "Prompt_Key"], keep=False)
    dup_details = (
        df.loc[dup_mask_all, ["Date_str", "Topic", "Sub-topic", "AI Platform", "Prompt"]]
        .drop_duplicates(subset=["Date_str", "Topic", "Sub-topic", "Prompt"])
        .sort_values(["Date_str", "Prompt"])
    )

    # 6. Near-duplicate Topic typo detector (e.g. "Understands" vs "Understand")
    topics = sorted(df["Topic"].dropna().unique().tolist())
    topic_typos = []
    for i in range(len(topics)):
        for j in range(i + 1, len(topics)):
            ratio = SequenceMatcher(None, topics[i].lower(), topics[j].lower()).ratio()
            if ratio >= 0.90:
                cnt_i = int((df["Topic"] == topics[i]).sum())
                cnt_j = int((df["Topic"] == topics[j]).sum())
                canonical = topics[i] if cnt_i >= cnt_j else topics[j]
                variant = topics[j] if cnt_i >= cnt_j else topics[i]
                topic_typos.append({
                    "Canonical Topic": canonical,
                    "Variant / Typo": variant,
                    "Similarity": round(ratio * 100, 1),
                    "Canonical Rows": max(cnt_i, cnt_j),
                    "Variant Rows": min(cnt_i, cnt_j),
                })
    topic_typos_df = pd.DataFrame(topic_typos)

    # 7. Model version transitions across runs
    model_switches = detect_model_switches(df)

    # 8. Error reason breakdown
    error_breakdown = (
        err_df.groupby(["Date_str", "AI Platform", "error_reason"])
        .size()
        .reset_index(name="Rows")
        .sort_values(["Date_str", "Rows"], ascending=[False, False])
        if not err_df.empty
        else pd.DataFrame(columns=["Date_str", "AI Platform", "error_reason", "Rows"])
    )

    return {
        "total_rows": total_rows,
        "error_rows": error_rows,
        "dup_rows": dup_rows,
        "valid_unique_rows": valid_unique_rows,
        "dates": dates,
        "platforms": platforms,
        "common_all_runs": common_all_runs,
        "matrix_all": matrix_all,
        "matrix_errors": matrix_errors,
        "matrix_valid_pct": matrix_valid_pct,
        "run_summary": run_summary_df,
        "dup_details": dup_details,
        "topic_typos": topic_typos_df,
        "model_switches": model_switches,
        "error_breakdown": error_breakdown,
    }


def detect_model_switches(df: pd.DataFrame) -> pd.DataFrame:
    """Detect when an AI Platform switched underlying Model between consecutive dates."""
    if "Model" not in df.columns:
        return pd.DataFrame(columns=["AI Platform", "From Date", "To Date", "Previous Model", "New Model"])

    dates = sorted(df["Date_str"].unique().tolist())
    rows = []
    for plat, g_plat in df.groupby("AI Platform"):
        prev_date = None
        prev_model = None
        for d in dates:
            sub = g_plat[g_plat["Date_str"] == d]
            if sub.empty:
                continue
            top_model = sub["Model"].value_counts().index[0]
            if prev_model is not None and top_model != prev_model:
                rows.append({
                    "AI Platform": plat,
                    "From Date": prev_date,
                    "To Date": d,
                    "Previous Model": prev_model,
                    "New Model": top_model,
                })
            prev_date = d
            prev_model = top_model
    return pd.DataFrame(rows)


def apply_hygiene_and_topic_fixes(
    df: pd.DataFrame,
    exclude_errors: bool = True,
    deduplicate: bool = True,
    merge_topic_typos: bool = True,
    topic_typos_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Apply selected data-cleaning switches without mutating raw input."""
    out = df.copy()
    if exclude_errors:
        out = out[~out["is_error_or_empty"]].copy()
    if deduplicate:
        out = out.drop_duplicates(subset=["Date_str", "AI Platform", "Prompt_Key"], keep="first").copy()
    if merge_topic_typos and topic_typos_df is not None and not topic_typos_df.empty:
        replace_map = dict(zip(topic_typos_df["Variant / Typo"], topic_typos_df["Canonical Topic"]))
        out["Topic"] = out["Topic"].replace(replace_map)
    return out


def apply_like_for_like(
    df: pd.DataFrame,
    selected_dates: List[str],
    strict_platform_match: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Filter strictly to prompts (or prompt+platform pairs) present across ALL selected dates."""
    sub = df[df["Date_str"].isin(selected_dates)].copy()
    if len(selected_dates) <= 1 or sub.empty:
        return sub, {
            "enabled": False,
            "selected_dates": selected_dates,
            "raw_rows": len(sub),
            "l4l_rows": len(sub),
            "common_prompts": int(sub["Prompt_Key"].nunique()) if not sub.empty else 0,
            "dropped_rows": 0,
        }

    if strict_platform_match:
        pair_sets = [
            set(zip(sub.loc[sub["Date_str"] == d, "Prompt_Key"], sub.loc[sub["Date_str"] == d, "AI Platform"]))
            for d in selected_dates
        ]
        common_pairs = set.intersection(*pair_sets) if pair_sets else set()
        pair_col = list(zip(sub["Prompt_Key"], sub["AI Platform"]))
        l4l_df = sub[[p in common_pairs for p in pair_col]].copy()
        common_prompts = int(l4l_df["Prompt_Key"].nunique())
    else:
        p_sets = [set(sub.loc[sub["Date_str"] == d, "Prompt_Key"]) for d in selected_dates]
        common_prompts_set = set.intersection(*p_sets) if p_sets else set()
        l4l_df = sub[sub["Prompt_Key"].isin(common_prompts_set)].copy()
        common_prompts = len(common_prompts_set)

    meta = {
        "enabled": True,
        "selected_dates": selected_dates,
        "raw_rows": len(sub),
        "l4l_rows": len(l4l_df),
        "common_prompts": common_prompts,
        "dropped_rows": len(sub) - len(l4l_df),
    }
    return l4l_df, meta
