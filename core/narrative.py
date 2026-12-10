"""Narrative framing matrix, Brand-vs-Competitor persona comparison, drift analysis, and HTML diffing."""
from __future__ import annotations

import html
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from core.analyzer import SENT_SPLIT_RE, _compile_brand_patterns
from core.coverage import apply_like_for_like, detect_model_switches
from core.loader import load_json_config


def build_brand_narrative_matrix(
    df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str = "en",
    top_n_brands: int = 12,
    min_sentences: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Isolate every sentence/bullet mentioning each brand and measure % mentioning
    each of the 10 multilingual baby-care narrative themes.
    Returns (matrix_df, brand_sentences_dict).
    """
    lexicons = load_json_config("lexicons.json")
    themes_cfg = lexicons.get(language, lexicons["en"])["themes"]
    theme_pats = {tname: re.compile(pat, re.IGNORECASE) for tname, pat in themes_cfg.items()}

    brand_pats = _compile_brand_patterns(brand_config["brands_map"])
    brand_sentences: Dict[str, List[str]] = defaultdict(list)
    brand_theme_hits: Dict[str, Counter] = {b: Counter() for b in brand_pats}

    for body in df["clean_body"].dropna().astype(str):
        segs = [s.strip() for s in SENT_SPLIT_RE.split(body) if len(s.strip()) >= 15]
        for seg in segs:
            for bname, bpat in brand_pats.items():
                if bpat.search(seg):
                    brand_sentences[bname].append(seg)
                    for tname, tpat in theme_pats.items():
                        if tpat.search(seg):
                            brand_theme_hits[bname][tname] += 1

    rows = []
    own_brand = brand_config["own_brand"]
    for bname, segs in brand_sentences.items():
        tot = len(segs)
        if tot < min_sentences and bname != own_brand:
            continue
        row: Dict[str, Any] = {
            "Brand": bname,
            "Role": brand_config["role_map"].get(bname, "Competitor"),
            "Brand Sentences": tot,
        }
        for tname in theme_pats:
            row[tname] = round(brand_theme_hits[bname][tname] / tot * 100, 1) if tot else 0.0
        rows.append(row)

    if not rows:
        return pd.DataFrame(), brand_sentences

    mat = pd.DataFrame(rows)
    # Keep own brand at top, then sort by sentence volume
    mat["_own"] = (mat["Brand"] == own_brand).astype(int)
    mat = mat.sort_values(["_own", "Brand Sentences"], ascending=[False, False]).drop(columns=["_own"])
    mat = mat.head(top_n_brands).reset_index(drop=True)
    return mat, brand_sentences


def extract_distinctive_phrases(
    brand_sentences: Dict[str, List[str]],
    brand_a: str,
    brand_b: str,
    language: str = "en",
    top_k: int = 12,
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    """
    Use lightweight TF-IDF log-odds contrast to find distinctive 1-2 word phrases
    that LLMs use for Brand A vs Brand B.
    """
    sents_a = brand_sentences.get(brand_a, [])
    sents_b = brand_sentences.get(brand_b, [])
    if len(sents_a) < 3 or len(sents_b) < 3:
        return [], []

    # Mask brand names themselves so distinctive descriptors surface instead of brand tokens
    mask_re = re.compile(
        r"\b(?:" + re.escape(brand_a) + r"|" + re.escape(brand_b) + r")\b",
        re.IGNORECASE,
    )
    doc_a = mask_re.sub(" ", " ".join(sents_a[:1500]))
    doc_b = mask_re.sub(" ", " ".join(sents_b[:1500]))

    try:
        lexicons = load_json_config("lexicons.json")
        sw = list(set(
            lexicons.get("en", {}).get("tfidf_stopwords", [])
            + lexicons.get(language, {}).get("tfidf_stopwords", [])
        ))
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=2000,
            stop_words=sw,
            token_pattern=r"(?u)\b[a-zA-ZÀ-ÖØ-öø-ÿŁłŚśŻżŹźĆćŃńĂăÂâÎîȘșȚț]{3,}\b",
        )
        X = vec.fit_transform([doc_a, doc_b]).toarray()
        vocab = vec.get_feature_names_out()
        diff = X[0] - X[1]

        top_a_idx = np.argsort(diff)[::-1][:top_k]
        top_b_idx = np.argsort(diff)[:top_k]

        phrases_a = [(str(vocab[i]), round(float(diff[i]), 3)) for i in top_a_idx if diff[i] > 0]
        phrases_b = [(str(vocab[i]), round(float(-diff[i]), 3)) for i in top_b_idx if diff[i] < 0]
        return phrases_a, phrases_b
    except Exception:
        return [], []


def track_own_sublines(
    df: pd.DataFrame,
    own_brand: str,
    sub_lines: List[str],
) -> pd.DataFrame:
    """Track which specific product sub-lines (e.g. Sensitive, Harmonie, Baby-Dry) LLMs mention."""
    present_df = df[df["own_present"]]
    n_pres = len(present_df)
    if n_pres == 0 or not sub_lines:
        return pd.DataFrame(columns=["Sub-Line", "Rows Mentioned", "% of Own-Brand Rows", "Avg Position"])

    bodies = present_df["clean_body"].fillna("").astype(str)
    rows = []
    for sl in sub_lines:
        pat = re.compile(r"(?<!\w)" + re.escape(sl) + r"(?!\w)", re.IGNORECASE)
        mask = bodies.str.contains(pat, na=False)
        cnt = int(mask.sum())
        if cnt > 0:
            rows.append({
                "Sub-Line": sl,
                "Rows Mentioned": cnt,
                "% of Own-Brand Rows": round(cnt / n_pres * 100, 1),
                "Avg Position": round(float(present_df.loc[mask, "own_position"].mean()), 2),
                "Rec Rate %": round(float(present_df.loc[mask, "own_recommended"].mean() * 100), 1),
            })
    if not rows:
        return pd.DataFrame(columns=["Sub-Line", "Rows Mentioned", "% of Own-Brand Rows", "Avg Position", "Rec Rate %"])
    return pd.DataFrame(rows).sort_values("Rows Mentioned", ascending=False).reset_index(drop=True)


def compute_behavior_and_narrative_drift(
    df: pd.DataFrame,
    date_a: str,
    date_b: str,
    strict_l4l: bool = True,
) -> Dict[str, Any]:
    """
    Compare Run A vs Run B (strictly Like-for-Like when enabled) across:
    - Model switches between Date A and Date B
    - Response Archetype shifts
    - Own-Brand Stance shifts
    - Format & Behavior shifts (word count, tables, headings, hedging, verdicts)
    - Prompt-level Movers & Shakers (Gained, Lost, Pos #1 Won/Lost, Stance Shifted)
    """
    if strict_l4l:
        comp_df, l4l_meta = apply_like_for_like(df, [date_a, date_b], strict_platform_match=True)
    else:
        comp_df = df[df["Date_str"].isin([date_a, date_b])].copy()
        l4l_meta = {
            "enabled": False,
            "selected_dates": [date_a, date_b],
            "raw_rows": len(comp_df),
            "l4l_rows": len(comp_df),
            "common_prompts": int(comp_df["Prompt_Key"].nunique()),
            "dropped_rows": 0,
        }

    df_a = comp_df[comp_df["Date_str"] == date_a].copy()
    df_b = comp_df[comp_df["Date_str"] == date_b].copy()

    # Model switches specifically between date_a and date_b
    model_switches = detect_model_switches(comp_df)

    # 1. Response Archetype shift
    arch_ct = (
        pd.crosstab(comp_df["response_archetype"], comp_df["Date_str"], normalize="columns") * 100
    ).round(1)
    if date_a in arch_ct.columns and date_b in arch_ct.columns:
        arch_ct["Delta (pp)"] = (arch_ct[date_b] - arch_ct[date_a]).round(1)
    arch_ct = arch_ct.reset_index().rename(columns={"response_archetype": "Response Archetype"})

    # 2. Own-Brand Stance shift
    stance_ct = (
        pd.crosstab(comp_df["own_stance"], comp_df["Date_str"], normalize="columns") * 100
    ).round(1)
    if date_a in stance_ct.columns and date_b in stance_ct.columns:
        stance_ct["Delta (pp)"] = (stance_ct[date_b] - stance_ct[date_a]).round(1)
    stance_ct = stance_ct.reset_index().rename(columns={"own_stance": "Brand Framing Stance"})

    # 3. Platform Format & Behavior Shift
    plat_rows = []
    for plat in sorted(comp_df["AI Platform"].unique()):
        ga = df_a[df_a["AI Platform"] == plat]
        gb = df_b[df_b["AI Platform"] == plat]
        if ga.empty or gb.empty:
            continue
        mod_a = ga["Model"].value_counts().index[0]
        mod_b = gb["Model"].value_counts().index[0]
        plat_rows.append({
            "AI Platform": plat,
            "Model A": mod_a,
            "Model B": mod_b,
            "Model Changed": "Yes" if mod_a != mod_b else "No",
            f"Presence % ({date_a})": round(ga["own_present"].mean() * 100, 1),
            f"Presence % ({date_b})": round(gb["own_present"].mean() * 100, 1),
            "Presence Δ (pp)": round((gb["own_present"].mean() - ga["own_present"].mean()) * 100, 1),
            f"Rec % ({date_a})": round(ga["own_recommended"].mean() * 100, 1),
            f"Rec % ({date_b})": round(gb["own_recommended"].mean() * 100, 1),
            f"Avg Words ({date_a})": round(float(ga["word_count"].mean()), 0),
            f"Avg Words ({date_b})": round(float(gb["word_count"].mean()), 0),
            f"Hedging % ({date_a})": round(ga["has_hedging"].mean() * 100, 1),
            f"Hedging % ({date_b})": round(gb["has_hedging"].mean() * 100, 1),
            f"Tables % ({date_a})": round(ga["has_table"].mean() * 100, 1),
            f"Tables % ({date_b})": round(gb["has_table"].mean() * 100, 1),
        })
    platform_shift_df = pd.DataFrame(plat_rows)

    # 4. Prompt x Platform Movers & Shakers (exact paired rows for Before/After diff viewer)
    key_cols = ["Prompt_Key", "AI Platform"]
    a_dedup = df_a.drop_duplicates(subset=key_cols)
    b_dedup = df_b.drop_duplicates(subset=key_cols)
    paired = pd.merge(
        a_dedup[
            key_cols + [
                "Topic", "Sub-topic", "Branded / Non-Branded", "Prompt", "Prompt (English)",
                "Model", "own_present", "own_position", "own_stance", "first_brand",
                "response_archetype", "word_count", "clean_body",
            ]
        ],
        b_dedup[
            key_cols + [
                "Model", "own_present", "own_position", "own_stance", "first_brand",
                "response_archetype", "word_count", "clean_body",
            ]
        ],
        on=key_cols,
        suffixes=("_A", "_B"),
        how="inner",
    )

    def _classify_change(r: pd.Series) -> str:
        pa, pb = bool(r["own_present_A"]), bool(r["own_present_B"])
        if not pa and pb:
            return "Gained Visibility"
        if pa and not pb:
            return "Lost Visibility"
        if pa and pb:
            pos_a, pos_b = r["own_position_A"], r["own_position_B"]
            if pos_a != 1 and pos_b == 1:
                return "Won Position #1"
            if pos_a == 1 and pos_b != 1:
                return "Displaced from #1"
            if r["own_stance_A"] != r["own_stance_B"]:
                return f"Stance Shift ({r['own_stance_A']} -> {r['own_stance_B']})"
            if r["response_archetype_A"] != r["response_archetype_B"]:
                return "Response Format / Archetype Shifted"
            return "Stable"
        if r["first_brand_A"] != r["first_brand_B"]:
            return "Competitor Leader Changed (Own Absent)"
        return "Stable (Own Absent)"

    if not paired.empty:
        paired["Change_Type"] = paired.apply(_classify_change, axis=1)
        paired["Word_Delta"] = paired["word_count_B"] - paired["word_count_A"]
    else:
        paired["Change_Type"] = []
        paired["Word_Delta"] = []

    return {
        "l4l_meta": l4l_meta,
        "model_switches": model_switches,
        "archetype_shift": arch_ct,
        "stance_shift": stance_ct,
        "platform_shift": platform_shift_df,
        "paired_diffs": paired,
    }


def highlight_response_html(
    text: str,
    brand_config: Dict[str, Any],
    language: str = "en",
) -> str:
    """Render safe HTML with color-coded highlights for Own Brand, Competitors, Recs, and Caveats."""
    if not text:
        return "<em>(Empty response)</em>"

    lexicons = load_json_config("lexicons.json")
    lang_lex = lexicons.get(language, lexicons["en"])
    rec_re = re.compile(lang_lex["recommendation"], re.IGNORECASE)
    cav_re = re.compile(lang_lex["caveat"], re.IGNORECASE)

    own_brand = brand_config["own_brand"]
    brand_pats = _compile_brand_patterns(brand_config["brands_map"])

    safe = html.escape(text)

    # Highlight recommendation & caveat cues first (underlines)
    safe = rec_re.sub(
        lambda m: f'<span style="border-bottom:2px solid #0072CE;background:#EBF5FF;padding:0 2px;border-radius:2px;">{m.group(0)}</span>',
        safe,
    )
    safe = cav_re.sub(
        lambda m: f'<span style="border-bottom:2px solid #D93025;background:#FCE8E6;padding:0 2px;border-radius:2px;">{m.group(0)}</span>',
        safe,
    )

    # Highlight brands (pill badges) - own brand green, competitors amber
    for bname, bpat in brand_pats.items():
        if bname == own_brand:
            style = "background:#D1FADF;color:#05603A;font-weight:700;padding:1px 4px;border-radius:4px;"
        else:
            style = "background:#FEF0C7;color:#93370D;font-weight:600;padding:1px 4px;border-radius:4px;"
        # Avoid replacing inside already inserted HTML tags
        parts = re.split(r"(<[^>]+>)", safe)
        for idx in range(0, len(parts), 2):
            parts[idx] = bpat.sub(lambda m, st=style: f'<span style="{st}">{m.group(0)}</span>', parts[idx])
        safe = "".join(parts)

    safe = safe.replace("\n", "<br>")
    return f'<div style="font-size:0.92rem;line-height:1.55;max-height:520px;overflow-y:auto;padding:12px;border:1px solid #E2E8F0;border-radius:8px;background:#FFFFFF;">{safe}</div>'
