"""Narrative themes, Competitor 'Known For' lanes, distinctive phrases, L4L drift, and HTML highlighting."""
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
    min_sentences: int = 3,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Measure what themes AI associates with each brand across all brand-mentioning sentences."""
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
            "Type": brand_config["role_map"].get(bname, "Competitor"),
            "Mentions Analyzed": tot,
        }
        for tname in theme_pats:
            row[tname] = round(brand_theme_hits[bname][tname] / tot * 100, 1) if tot else 0.0
        rows.append(row)

    if not rows:
        return pd.DataFrame(), brand_sentences

    mat = pd.DataFrame(rows)
    mat["_own"] = (mat["Brand"] == own_brand).astype(int)
    mat = mat.sort_values(["_own", "Mentions Analyzed"], ascending=[False, False]).drop(columns=["_own"])
    return mat.head(top_n_brands).reset_index(drop=True), brand_sentences


def summarize_brand_lanes(mat_df: pd.DataFrame, bench_df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn the big 10-column narrative matrix into a simple, client-friendly table:
    Brand | Known Most For (#1) | Also Known For (#2) | Visible In (%) | Recommended When Mentioned (%)
    """
    if mat_df.empty:
        return pd.DataFrame()
    theme_cols = [c for c in mat_df.columns if c not in ("Brand", "Type", "Mentions Analyzed")]
    bench_lookup = bench_df.set_index("Brand").to_dict("index") if not bench_df.empty else {}

    rows = []
    for _, r in mat_df.iterrows():
        bname = r["Brand"]
        scored = sorted([(t, float(r[t])) for t in theme_cols], key=lambda x: -x[1])
        top1 = f"{scored[0][0]} ({scored[0][1]:.0f}%)" if scored and scored[0][1] > 0 else "General / Mixed"
        top2 = f"{scored[1][0]} ({scored[1][1]:.0f}%)" if len(scored) > 1 and scored[1][1] > 0 else "—"
        binfo = bench_lookup.get(bname, {})
        rows.append({
            "Brand": bname,
            "Role": r["Type"],
            "What AI Associates It With Most": top1,
            "Secondary Association": top2,
            "Mentioned In (%)": binfo.get("Mentioned In (%)", 0.0),
            "Recommended When Mentioned (%)": binfo.get("Recommended When Mentioned (%)", 0.0),
        })
    return pd.DataFrame(rows)


def extract_distinctive_phrases(
    brand_sentences: Dict[str, List[str]],
    brand_a: str,
    brand_b: str,
    language: str = "en",
    top_k: int = 8,
) -> Tuple[List[str], List[str]]:
    """Find distinctive words/phrases AI uses for Brand A vs Brand B."""
    sents_a = brand_sentences.get(brand_a, [])
    sents_b = brand_sentences.get(brand_b, [])
    if len(sents_a) < 3 or len(sents_b) < 3:
        return [], []

    mask_re = re.compile(r"\b(?:" + re.escape(brand_a) + r"|" + re.escape(brand_b) + r")\b", re.IGNORECASE)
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
        pa = [str(vocab[i]) for i in np.argsort(diff)[::-1][:top_k] if diff[i] > 0]
        pb = [str(vocab[i]) for i in np.argsort(diff)[:top_k] if diff[i] < 0]
        return pa, pb
    except Exception:
        return [], []


def track_own_sublines(df: pd.DataFrame, sub_lines: List[str]) -> pd.DataFrame:
    present_df = df[df["own_present"]]
    n_pres = len(present_df)
    if n_pres == 0 or not sub_lines:
        return pd.DataFrame()

    bodies = present_df["clean_body"].fillna("").astype(str)
    rows = []
    for sl in sub_lines:
        pat = re.compile(r"(?<!\w)" + re.escape(sl) + r"(?!\w)", re.IGNORECASE)
        mask = bodies.str.contains(pat, na=False)
        cnt = int(mask.sum())
        if cnt > 0:
            rows.append({
                "Product Range": sl,
                "Answers Mentioned": cnt,
                "% of Our Mentions": round(cnt / n_pres * 100, 1),
                "Recommended (%)": round(float(present_df.loc[mask, "own_recommended"].mean() * 100), 1),
            })
    return pd.DataFrame(rows).sort_values("Answers Mentioned", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def compute_run_comparison(
    df: pd.DataFrame,
    date_a: str,
    date_b: str,
    fair_l4l: bool = True,
) -> Dict[str, Any]:
    """Compare two run dates cleanly with automatic Apples-to-Apples fairness and model change tracking."""
    if fair_l4l:
        comp_df, meta = apply_like_for_like(df, [date_a, date_b], strict_platform_match=True)
    else:
        comp_df = df[df["Date_str"].isin([date_a, date_b])].copy()
        meta = {
            "enabled": False, "raw_rows": len(comp_df), "l4l_rows": len(comp_df),
            "common_prompts": int(comp_df["Prompt_Key"].nunique()), "dropped_rows": 0,
        }

    df_a = comp_df[comp_df["Date_str"] == date_a].copy()
    df_b = comp_df[comp_df["Date_str"] == date_b].copy()
    model_switches = detect_model_switches(comp_df)

    # Headline deltas
    def _m(g: pd.DataFrame) -> Dict[str, float]:
        if g.empty:
            return {"pres": 0.0, "pos1": 0.0, "rec": 0.0, "caut": 0.0, "words": 0.0, "agnostic": 0.0}
        p = g[g["own_present"]]
        return {
            "pres": round(float(g["own_present"].mean() * 100), 1),
            "pos1": round(float(p["own_pos1"].mean() * 100), 1) if len(p) else 0.0,
            "rec": round(float(g["own_recommended"].mean() * 100), 1),
            "caut": round(float((p["own_stance"] == "Cautious / Concerns Raised").mean() * 100), 1) if len(p) else 0.0,
            "words": round(float(g["word_count"].mean()), 0),
            "agnostic": round(float((g["num_brands_found"] == 0).mean() * 100), 1),
        }

    ma, mb = _m(df_a), _m(df_b)

    # Platform shift table
    plat_rows = []
    for plat in sorted(comp_df["AI Platform"].unique()):
        ga, gb = df_a[df_a["AI Platform"] == plat], df_b[df_b["AI Platform"] == plat]
        if ga.empty or gb.empty:
            continue
        mod_a = ga["Model"].value_counts().index[0]
        mod_b = gb["Model"].value_counts().index[0]
        pa, pb = round(ga["own_present"].mean() * 100, 1), round(gb["own_present"].mean() * 100, 1)
        plat_rows.append({
            "AI Platform": plat,
            "AI Updated?": f"Yes ({mod_a} → {mod_b})" if mod_a != mod_b else "No",
            f"Visible ({date_a})": f"{pa}%",
            f"Visible ({date_b})": f"{pb}%",
            "Change (pts)": round(pb - pa, 1),
            f"Avg Length ({date_a})": f"{ga['word_count'].mean():.0f} words",
            f"Avg Length ({date_b})": f"{gb['word_count'].mean():.0f} words",
        })

    # Exact paired prompts for Before vs After spotlight
    key_cols = ["Prompt_Key", "AI Platform"]
    paired = pd.merge(
        df_a.drop_duplicates(subset=key_cols)[
            key_cols + ["Topic", "Branded / Non-Branded", "Prompt", "Prompt (English)", "Model", "own_present", "own_position", "own_stance", "first_brand", "response_archetype", "word_count", "clean_body"]
        ],
        df_b.drop_duplicates(subset=key_cols)[
            key_cols + ["Model", "own_present", "own_position", "own_stance", "first_brand", "response_archetype", "word_count", "clean_body"]
        ],
        on=key_cols,
        suffixes=("_A", "_B"),
        how="inner",
    )

    def _lbl(r: pd.Series) -> str:
        pa, pb = bool(r["own_present_A"]), bool(r["own_present_B"])
        if not pa and pb:
            return "We Appeared (Win)"
        if pa and not pb:
            return "We Disappeared (Loss)"
        if pa and pb:
            if r["own_position_A"] != 1 and r["own_position_B"] == 1:
                return "Moved Up to #1 (Win)"
            if r["own_position_A"] == 1 and r["own_position_B"] != 1:
                return "Lost #1 Spot (Loss)"
            if r["own_stance_A"] != r["own_stance_B"]:
                return f"Tone Shifted: {r['own_stance_A']} → {r['own_stance_B']}"
            return "No Major Change"
        return "Not Mentioned in Either Run"

    if not paired.empty:
        paired["What Changed"] = paired.apply(_lbl, axis=1)
    else:
        paired["What Changed"] = []

    return {
        "meta": meta,
        "date_a": date_a,
        "date_b": date_b,
        "metrics_a": ma,
        "metrics_b": mb,
        "model_switches": model_switches,
        "platform_shift": pd.DataFrame(plat_rows),
        "paired_diffs": paired,
    }


def highlight_response_html(text: str, brand_config: Dict[str, Any], language: str = "en") -> str:
    """Clean color-coded verbatim answer box for non-technical readers."""
    if not text:
        return "<em>(Empty response)</em>"
    lexicons = load_json_config("lexicons.json")
    lang_lex = lexicons.get(language, lexicons["en"])
    own_brand = brand_config["own_brand"]
    brand_pats = _compile_brand_patterns(brand_config["brands_map"])

    safe = html.escape(text)
    safe = re.sub(
        lang_lex["recommendation"],
        lambda m: f'<span style="border-bottom:2px solid #0066CC;background:#EDF6FF;padding:0 2px;border-radius:2px;">{m.group(0)}</span>',
        safe,
        flags=re.IGNORECASE,
    )
    safe = re.sub(
        lang_lex["caveat"],
        lambda m: f'<span style="border-bottom:2px solid #D92D20;background:#FEF3F2;padding:0 2px;border-radius:2px;">{m.group(0)}</span>',
        safe,
        flags=re.IGNORECASE,
    )

    for bname, bpat in brand_pats.items():
        if bname == own_brand:
            style = "background:#D1FADF;color:#05603A;font-weight:700;padding:1px 5px;border-radius:4px;"
        else:
            style = "background:#FEF0C7;color:#93370D;font-weight:600;padding:1px 5px;border-radius:4px;"
        parts = re.split(r"(<[^>]+>)", safe)
        for idx in range(0, len(parts), 2):
            parts[idx] = bpat.sub(lambda m, st=style: f'<span style="{st}">{m.group(0)}</span>', parts[idx])
        safe = "".join(parts)

    safe = safe.replace("\n", "<br>")
    return (
        '<div style="font-size:0.93rem;line-height:1.6;max-height:460px;overflow-y:auto;'
        'padding:14px 16px;border:1px solid #E4E7EC;border-radius:10px;background:#FFFFFF;color:#1D2939;">'
        f"{safe}</div>"
    )
