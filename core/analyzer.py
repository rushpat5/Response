"""Full-corpus brand, stance, response archetype, format fingerprint, and KPI engine."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from core.loader import load_json_config, normalize_text_key

TABLE_RE = re.compile(r"\n\|.*\|.*\n\|[\s\-:]+\|")
BULLET_RE = re.compile(r"(?m)^\s*[\*\-•]\s+")
NUM_LIST_RE = re.compile(r"(?m)^\s*\d+[\.\)]\s+")
HEADING_MD_RE = re.compile(r"(?m)^#{1,4}\s+")
SENT_SPLIT_RE = re.compile(r"(?:\n+|(?<=[\.\!\?])\s+)")


def _compile_brand_patterns(brands_map: Dict[str, List[str]]) -> Dict[str, re.Pattern]:
    compiled: Dict[str, re.Pattern] = {}
    for bname, aliases in brands_map.items():
        # Include accent-stripped variants as well for robustness
        expanded = set()
        for a in aliases:
            a_clean = a.strip()
            if a_clean:
                expanded.add(a_clean)
                no_acc = normalize_text_key(a_clean)
                if no_acc and no_acc != a_clean.lower():
                    expanded.add(no_acc)
        escaped = sorted([re.escape(x) for x in expanded], key=len, reverse=True)
        if escaped:
            compiled[bname] = re.compile(r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)", re.IGNORECASE)
    return compiled


def analyze_corpus(
    df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str = "en",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Analyze every row in df for:
    - Brand presence, mention counts, first-mention position, % Pos 1
    - Brand-specific stance (Recommended Unqualified / Recommended w/ Caveat / Cautioned / Neutral)
    - Response archetype (6 behavioral types)
    - Format fingerprint (words, tables, bullets, numbered lists, headings, hedging, verdicts)
    """
    lexicons = load_json_config("lexicons.json")
    lang_lex = lexicons.get(language, lexicons["en"])

    rec_re = re.compile(lang_lex["recommendation"], re.IGNORECASE)
    cav_re = re.compile(lang_lex["caveat"], re.IGNORECASE)
    neg_re = re.compile(lang_lex["negative"], re.IGNORECASE)
    hedge_re = re.compile(lang_lex["hedging"], re.IGNORECASE)
    verdict_re = re.compile(lang_lex["verdict"], re.IGNORECASE)

    own_brand = brand_config["own_brand"]
    brands_map = brand_config["brands_map"]
    brand_pats = _compile_brand_patterns(brands_map)
    all_brands = list(brand_pats.keys())

    out = df.copy().reset_index(drop=True)
    n = len(out)

    # Row-level outputs
    own_present = np.zeros(n, dtype=bool)
    own_mentions = np.zeros(n, dtype=int)
    own_position = np.full(n, np.nan, dtype=float)
    own_pos1 = np.zeros(n, dtype=bool)
    own_stance: List[str] = []
    own_sentiment: List[str] = []
    own_recommended = np.zeros(n, dtype=bool)

    total_tracked_mentions = np.zeros(n, dtype=int)
    num_brands_found = np.zeros(n, dtype=int)
    first_brand_col: List[str] = []
    brands_list_col: List[str] = []
    recommended_brands_col: List[str] = []
    archetype_col: List[str] = []

    word_counts = np.zeros(n, dtype=int)
    has_table = np.zeros(n, dtype=bool)
    has_bullets = np.zeros(n, dtype=bool)
    has_numbered = np.zeros(n, dtype=bool)
    has_headings = np.zeros(n, dtype=bool)
    has_hedging = np.zeros(n, dtype=bool)
    has_verdict = np.zeros(n, dtype=bool)

    # Brand-level accumulators for fast downstream charts
    brand_row_presence: Counter = Counter()
    brand_total_mentions: Counter = Counter()
    brand_pos_list: Dict[str, List[int]] = defaultdict(list)
    brand_pos1_count: Counter = Counter()
    brand_stance_counts: Dict[str, Counter] = {b: Counter() for b in all_brands}
    brand_rec_rows: Counter = Counter()

    # Co-mention accumulators relative to own_brand
    comention_total: Counter = Counter()
    comention_before_own: Counter = Counter()
    comention_after_own: Counter = Counter()
    displaced_by_pos1: Counter = Counter()  # Non-branded rows where own is absent or >1

    bodies = out["clean_body"].fillna("").astype(str).tolist()
    bnb_vals = out["Branded / Non-Branded"].fillna("").astype(str).tolist()

    for i, body in enumerate(bodies):
        # Format fingerprint
        w_cnt = len(body.split())
        word_counts[i] = w_cnt
        b_tbl = bool(TABLE_RE.search(body))
        b_bul = bool(BULLET_RE.search(body))
        b_num = bool(NUM_LIST_RE.search(body))
        b_hdg = bool(HEADING_MD_RE.search(body))
        b_hdg_txt = bool(hedge_re.search(body))
        b_vrd = bool(verdict_re.search(body))

        has_table[i] = b_tbl
        has_bullets[i] = b_bul
        has_numbered[i] = b_num
        has_headings[i] = b_hdg
        has_hedging[i] = b_hdg_txt
        has_verdict[i] = b_vrd

        # Brand mentions & first-occurrence positions
        first_offsets: Dict[str, int] = {}
        row_counts: Dict[str, int] = {}
        for bname, bpat in brand_pats.items():
            matches = list(bpat.finditer(body))
            if matches:
                first_offsets[bname] = matches[0].start()
                row_counts[bname] = len(matches)

        ordered_brands = [b for b, _ in sorted(first_offsets.items(), key=lambda x: x[1])]
        num_b = len(ordered_brands)
        num_brands_found[i] = num_b
        total_tracked_mentions[i] = sum(row_counts.values())
        brands_list_col.append(", ".join(ordered_brands))
        first_brand_col.append(ordered_brands[0] if ordered_brands else "")

        # Segment-level stance for every brand present in this response
        segs = [s.strip() for s in SENT_SPLIT_RE.split(body) if len(s.strip()) >= 12]
        row_rec_brands: List[str] = []

        own_row_stance = "Not Mentioned"
        own_row_sent = "Not Mentioned"

        for rank_idx, bname in enumerate(ordered_brands, start=1):
            brand_row_presence[bname] += 1
            brand_total_mentions[bname] += row_counts[bname]
            brand_pos_list[bname].append(rank_idx)
            if rank_idx == 1:
                brand_pos1_count[bname] += 1

            bpat = brand_pats[bname]
            b_segs = [s for s in segs if bpat.search(s)]
            b_text = " ".join(b_segs)

            is_rec = bool(rec_re.search(b_text)) or (rank_idx == 1 and b_num and bool(rec_re.search(body[:350])))
            is_cav = bool(cav_re.search(b_text))
            is_neg = bool(neg_re.search(b_text))

            if is_neg:
                stance = "Cautioned / Critiqued"
                sent = "Negative"
            elif is_rec and not is_cav:
                stance = "Recommended (Unqualified)"
                sent = "Positive"
                brand_rec_rows[bname] += 1
                row_rec_brands.append(bname)
            elif is_rec and is_cav:
                stance = "Recommended with Caveat"
                sent = "Positive"
                brand_rec_rows[bname] += 1
                row_rec_brands.append(bname)
            elif is_cav:
                stance = "Cautioned / Critiqued"
                sent = "Negative" if bool(re.search(r"\b(?:toxic|avoid|evitar|vermeiden|unika|rash|irritat|alerg)", b_text, re.I)) else "Neutral"
            else:
                stance = "Neutral / Factual"
                sent = "Neutral"

            brand_stance_counts[bname][stance] += 1

            if bname == own_brand:
                own_present[i] = True
                own_mentions[i] = row_counts[bname]
                own_position[i] = float(rank_idx)
                own_pos1[i] = (rank_idx == 1)
                own_recommended[i] = stance.startswith("Recommended")
                own_row_stance = stance
                own_row_sent = sent

        own_stance.append(own_row_stance)
        own_sentiment.append(own_row_sent)
        recommended_brands_col.append(", ".join(row_rec_brands))

        # Co-mentions & displacement
        if own_brand in first_offsets:
            own_off = first_offsets[own_brand]
            for bname, boff in first_offsets.items():
                if bname == own_brand:
                    continue
                comention_total[bname] += 1
                if boff < own_off:
                    comention_before_own[bname] += 1
                else:
                    comention_after_own[bname] += 1

        if bnb_vals[i] == "Non-Branded" and ordered_brands and ordered_brands[0] != own_brand:
            displaced_by_pos1[ordered_brands[0]] += 1

        # Response Archetype classification (6 behavioral archetypes)
        body_has_rec = bool(rec_re.search(body))
        if num_b == 0:
            arch = "Educational / Brand-Agnostic (0 brands)"
        elif num_b == 1 and own_present[i]:
            arch = f"{own_brand}-Exclusive Answer"
        elif num_b == 1 and not own_present[i]:
            arch = "Single Competitor Pick (No Own Brand)"
        elif num_b >= 2 and body_has_rec and (b_bul or b_num or b_tbl):
            arch = "Ranked / Categorized Brand Shortlist"
        elif num_b >= 2 and b_hdg_txt:
            arch = "Hedged Multi-Brand Comparison"
        else:
            arch = "General Multi-Brand Mention"
        archetype_col.append(arch)

    out["own_present"] = own_present
    out["own_mentions"] = own_mentions
    out["own_position"] = own_position
    out["own_pos1"] = own_pos1
    out["own_recommended"] = own_recommended
    out["own_stance"] = own_stance
    out["own_sentiment"] = own_sentiment
    out["total_tracked_mentions"] = total_tracked_mentions
    out["num_brands_found"] = num_brands_found
    out["first_brand"] = first_brand_col
    out["brands_found"] = brands_list_col
    out["recommended_brands"] = recommended_brands_col
    out["response_archetype"] = archetype_col
    out["word_count"] = word_counts
    out["has_table"] = has_table
    out["has_bullets"] = has_bullets
    out["has_numbered"] = has_numbered
    out["has_headings"] = has_headings
    out["has_hedging"] = has_hedging
    out["has_verdict"] = has_verdict

    # Build Brand Benchmark table
    total_all_mentions = sum(brand_total_mentions.values())
    bench_rows = []
    for bname in all_brands:
        pres_cnt = brand_row_presence[bname]
        ment_cnt = brand_total_mentions[bname]
        pos_vals = brand_pos_list[bname]
        rec_cnt = brand_rec_rows[bname]
        sc = brand_stance_counts[bname]
        bench_rows.append({
            "Brand": bname,
            "Role": brand_config["role_map"].get(bname, "Competitor"),
            "Rows Present": pres_cnt,
            "Presence %": round(pres_cnt / n * 100, 1) if n else 0.0,
            "Brand SOV %": round(ment_cnt / total_all_mentions * 100, 1) if total_all_mentions else 0.0,
            "Avg Position": round(float(np.mean(pos_vals)), 2) if pos_vals else np.nan,
            "% in Pos 1": round(brand_pos1_count[bname] / pres_cnt * 100, 1) if pres_cnt else 0.0,
            "Recommended % (of All Rows)": round(rec_cnt / n * 100, 1) if n else 0.0,
            "Rec Rate (When Mentioned %)": round(rec_cnt / pres_cnt * 100, 1) if pres_cnt else 0.0,
            "Unqualified Rec": sc["Recommended (Unqualified)"],
            "Rec w/ Caveat": sc["Recommended with Caveat"],
            "Cautioned / Critiqued": sc["Cautioned / Critiqued"],
            "Neutral / Factual": sc["Neutral / Factual"],
        })
    brand_benchmark_df = pd.DataFrame(bench_rows).sort_values("Presence %", ascending=False).reset_index(drop=True)

    # Co-mention summary table
    own_rows_total = int(own_present.sum())
    comention_rows = []
    for bname in all_brands:
        if bname == own_brand:
            continue
        co = comention_total[bname]
        bef = comention_before_own[bname]
        aft = comention_after_own[bname]
        disp = displaced_by_pos1[bname]
        if co > 0 or disp > 0:
            comention_rows.append({
                "Competitor": bname,
                "Co-Mentioned Rows": co,
                "% of Own-Brand Rows": round(co / own_rows_total * 100, 1) if own_rows_total else 0.0,
                "Appears BEFORE Own Brand": bef,
                "Appears AFTER Own Brand": aft,
                "% Before Own Brand": round(bef / co * 100, 1) if co else 0.0,
                "Non-Branded #1 Displacements": disp,
                "Rec Rate When Mentioned %": round(brand_rec_rows[bname] / brand_row_presence[bname] * 100, 1) if brand_row_presence[bname] else 0.0,
            })
    comention_df = pd.DataFrame(comention_rows).sort_values("Co-Mentioned Rows", ascending=False).reset_index(drop=True) if comention_rows else pd.DataFrame()

    summary = {
        "brand_benchmark": brand_benchmark_df,
        "comention_df": comention_df,
    }
    return out, summary


def compute_rag_kpis(
    df: pd.DataFrame,
    citation_sov_pct: float = 0.0,
) -> Dict[str, Any]:
    """Calculate official Nexus-aligned KPIs + RAG status from analyzed DataFrame."""
    n = len(df)
    if n == 0:
        return {}

    presence_pct = float(df["own_present"].mean() * 100)
    tot_mentions = int(df["total_tracked_mentions"].sum())
    own_m = int(df["own_mentions"].sum())
    brand_sov_pct = (own_m / tot_mentions * 100) if tot_mentions > 0 else 0.0

    present_df = df[df["own_present"]]
    n_pres = len(present_df)
    avg_pos = float(present_df["own_position"].mean()) if n_pres > 0 else np.nan
    pos1_pct = float(present_df["own_pos1"].mean() * 100) if n_pres > 0 else 0.0
    rec_rate_all = float(df["own_recommended"].mean() * 100)
    rec_rate_when_mentioned = float(present_df["own_recommended"].mean() * 100) if n_pres > 0 else 0.0

    # Favorability & Negative % on rows where own brand is mentioned
    if n_pres > 0:
        pos_cnt = int((present_df["own_sentiment"] == "Positive").sum())
        neu_cnt = int((present_df["own_sentiment"] == "Neutral").sum())
        neg_cnt = int((present_df["own_sentiment"] == "Negative").sum())
        # Favorability proxy: Positive + 0.5 * Neutral over mentioned rows
        favorability_pct = (pos_cnt + 0.5 * neu_cnt) / n_pres * 100
        neg_pct = neg_cnt / n_pres * 100
        cautioned_pct = float((present_df["own_stance"] == "Cautioned / Critiqued").mean() * 100)
    else:
        favorability_pct = 0.0
        neg_pct = 0.0
        cautioned_pct = 0.0

    def rag_high(val: float, low_thr: float, high_thr: float) -> str:
        if val < low_thr:
            return "Low (Red)"
        if val <= high_thr:
            return "Medium (Amber)"
        return "High (Green)"

    def rag_pos(val: float) -> str:
        if np.isnan(val):
            return "N/A"
        if val > 3.0:
            return "Low (Red)"
        if val >= 1.5:
            return "Medium (Amber)"
        return "High (Green)"

    def rag_fav(val: float) -> str:
        if val < 50.0:
            return "Negative (Red)"
        if val <= 55.0:
            return "Neutral (Amber)"
        return "Positive (Green)"

    return {
        "rows": n,
        "Brand SOV %": {"value": round(brand_sov_pct, 1), "rag": rag_high(brand_sov_pct, 20, 30), "target": ">30%"},
        "Presence %": {"value": round(presence_pct, 1), "rag": rag_high(presence_pct, 55, 75), "target": ">75%"},
        "Avg Position": {"value": round(avg_pos, 2) if not np.isnan(avg_pos) else None, "rag": rag_pos(avg_pos), "target": "<1.5"},
        "% in Position 1": {"value": round(pos1_pct, 1), "rag": rag_high(pos1_pct, 50, 70), "target": ">70%"},
        "Recommendation Rate %": {"value": round(rec_rate_all, 1), "rag": "Benchmark", "target": "Higher is better"},
        "Rec Rate (When Mentioned) %": {"value": round(rec_rate_when_mentioned, 1), "rag": "Benchmark", "target": "Higher is better"},
        "Brand Favorability (Proxy) %": {"value": round(favorability_pct, 1), "rag": rag_fav(favorability_pct), "target": ">55%"},
        "% Cautioned / Critiqued": {"value": round(cautioned_pct, 1), "rag": "Monitor", "target": "Lower is better"},
        "% Negative Responses": {"value": round(neg_pct, 1), "rag": "Monitor", "target": "Lower is better"},
        "Citation SOV (B.com) %": {"value": round(citation_sov_pct, 2), "rag": rag_high(citation_sov_pct, 1.0, 2.0), "target": ">2%"},
    }


def compute_kpi_breakdown(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute core KPIs grouped by Platform, Topic, Sub-topic, Search Intent, or Branded/Non-Branded."""
    rows = []
    for key, g in df.groupby(group_col, dropna=False):
        n = len(g)
        pres = g[g["own_present"]]
        tot_m = int(g["total_tracked_mentions"].sum())
        own_m = int(g["own_mentions"].sum())
        rows.append({
            group_col: key,
            "Rows": n,
            "Presence %": round(g["own_present"].mean() * 100, 1) if n else 0.0,
            "Brand SOV %": round(own_m / tot_m * 100, 1) if tot_m else 0.0,
            "Avg Position": round(float(pres["own_position"].mean()), 2) if len(pres) else np.nan,
            "% in Pos 1": round(pres["own_pos1"].mean() * 100, 1) if len(pres) else 0.0,
            "Recommended %": round(g["own_recommended"].mean() * 100, 1) if n else 0.0,
            "Cautioned % (of Mentioned)": round((pres["own_stance"] == "Cautioned / Critiqued").mean() * 100, 1) if len(pres) else 0.0,
            "Brand-Agnostic %": round((g["num_brands_found"] == 0).mean() * 100, 1) if n else 0.0,
            "Avg Words": round(float(g["word_count"].mean()), 0) if n else 0.0,
        })
    return pd.DataFrame(rows).sort_values("Rows", ascending=False).reset_index(drop=True)
