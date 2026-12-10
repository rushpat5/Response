"""Core brand visibility, stance, response style, and co-mention analytics (Client-Friendly Edition)."""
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
    """Analyze every AI answer for visibility, position, recommendation tone, and answer style."""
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

    own_present = np.zeros(n, dtype=bool)
    own_mentions = np.zeros(n, dtype=int)
    own_position = np.full(n, np.nan, dtype=float)
    own_pos1 = np.zeros(n, dtype=bool)
    own_recommended = np.zeros(n, dtype=bool)
    own_stance: List[str] = []
    own_sentiment: List[str] = []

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

    brand_row_presence: Counter = Counter()
    brand_total_mentions: Counter = Counter()
    brand_pos_list: Dict[str, List[int]] = defaultdict(list)
    brand_pos1_count: Counter = Counter()
    brand_stance_counts: Dict[str, Counter] = {b: Counter() for b in all_brands}
    brand_rec_rows: Counter = Counter()

    comention_total: Counter = Counter()
    comention_before_own: Counter = Counter()
    comention_after_own: Counter = Counter()
    displaced_by_pos1: Counter = Counter()

    bodies = out["clean_body"].fillna("").astype(str).tolist()
    bnb_vals = out["Branded / Non-Branded"].fillna("").astype(str).tolist()

    for i, body in enumerate(bodies):
        word_counts[i] = len(body.split())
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
            b_text = " ".join(s for s in segs if bpat.search(s))

            is_rec = bool(rec_re.search(b_text)) or (rank_idx == 1 and b_num and bool(rec_re.search(body[:350])))
            is_cav = bool(cav_re.search(b_text))
            is_neg = bool(neg_re.search(b_text))

            if is_neg:
                stance = "Cautious / Concerns Raised"
                sent = "Negative"
            elif is_rec and not is_cav:
                stance = "Strongly Recommended"
                sent = "Positive"
                brand_rec_rows[bname] += 1
                row_rec_brands.append(bname)
            elif is_rec and is_cav:
                stance = "Recommended (With a 'But...')"
                sent = "Positive"
                brand_rec_rows[bname] += 1
                row_rec_brands.append(bname)
            elif is_cav:
                stance = "Cautious / Concerns Raised"
                sent = "Negative" if bool(re.search(r"\b(?:toxic|avoid|evitar|vermeiden|unika|rash|irritat|alerg)", b_text, re.I)) else "Neutral"
            else:
                stance = "Neutral Mention"
                sent = "Neutral"

            brand_stance_counts[bname][stance] += 1

            if bname == own_brand:
                own_present[i] = True
                own_mentions[i] = row_counts[bname]
                own_position[i] = float(rank_idx)
                own_pos1[i] = (rank_idx == 1)
                own_recommended[i] = stance.startswith("Strongly") or stance.startswith("Recommended")
                own_row_stance = stance
                own_row_sent = sent

        own_stance.append(own_row_stance)
        own_sentiment.append(own_row_sent)
        recommended_brands_col.append(", ".join(row_rec_brands))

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

        # Plain-English Response Style categories
        body_has_rec = bool(rec_re.search(body))
        if num_b == 0:
            arch = "Parenting Advice Only (No Brands Named)"
        elif num_b == 1 and own_present[i]:
            arch = f"Only {own_brand} Named"
        elif num_b == 1 and not own_present[i]:
            arch = "Single Competitor Pick (Without Us)"
        elif num_b >= 2 and body_has_rec and (b_bul or b_num or b_tbl):
            arch = "Shopping Shortlist ('Best For X')"
        elif num_b >= 2 and b_hdg_txt:
            arch = "Cautious Comparison ('Depends on Baby')"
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
            "Type": brand_config["role_map"].get(bname, "Competitor"),
            "Answers Mentioned": pres_cnt,
            "Mentioned In (%)": round(pres_cnt / n * 100, 1) if n else 0.0,
            "Share of Brand Voice (%)": round(ment_cnt / total_all_mentions * 100, 1) if total_all_mentions else 0.0,
            "Avg Order Named": round(float(np.mean(pos_vals)), 2) if pos_vals else np.nan,
            "Named First (%)": round(brand_pos1_count[bname] / pres_cnt * 100, 1) if pres_cnt else 0.0,
            "Recommended (% of All)": round(rec_cnt / n * 100, 1) if n else 0.0,
            "Recommended When Mentioned (%)": round(rec_cnt / pres_cnt * 100, 1) if pres_cnt else 0.0,
            "Strongly Recommended": sc["Strongly Recommended"],
            "Recommended (With a 'But...')": sc["Recommended (With a 'But...')"],
            "Cautious / Concerns Raised": sc["Cautious / Concerns Raised"],
            "Neutral Mention": sc["Neutral Mention"],
        })
    brand_benchmark_df = pd.DataFrame(bench_rows).sort_values("Mentioned In (%)", ascending=False).reset_index(drop=True)

    own_rows_total = int(own_present.sum())
    comention_rows = []
    for bname in all_brands:
        if bname == own_brand:
            continue
        co = comention_total[bname]
        bef = comention_before_own[bname]
        disp = displaced_by_pos1[bname]
        if co > 0 or disp > 0:
            comention_rows.append({
                "Competitor": bname,
                "Appears Alongside Us": co,
                "% of Our Answers": round(co / own_rows_total * 100, 1) if own_rows_total else 0.0,
                "Named BEFORE Us": bef,
                "Named Before Us (%)": round(bef / co * 100, 1) if co else 0.0,
                "Takes #1 Spot on Generic Questions": disp,
                "Recommended When Mentioned (%)": round(brand_rec_rows[bname] / brand_row_presence[bname] * 100, 1) if brand_row_presence[bname] else 0.0,
            })
    comention_df = pd.DataFrame(comention_rows).sort_values("Takes #1 Spot on Generic Questions", ascending=False).reset_index(drop=True) if comention_rows else pd.DataFrame()

    return out, {"brand_benchmark": brand_benchmark_df, "comention_df": comention_df}


def compute_executive_kpis(df: pd.DataFrame, citation_sov_pct: float = 0.0) -> Dict[str, Any]:
    """Compute plain-English KPI cards mapped to official Nexus RAG thresholds."""
    n = len(df)
    if n == 0:
        return {}

    presence_pct = float(df["own_present"].mean() * 100)
    tot_m = int(df["total_tracked_mentions"].sum())
    own_m = int(df["own_mentions"].sum())
    sov_pct = (own_m / tot_m * 100) if tot_m > 0 else 0.0

    pres = df[df["own_present"]]
    n_pres = len(pres)
    avg_pos = float(pres["own_position"].mean()) if n_pres else np.nan
    pos1_pct = float(pres["own_pos1"].mean() * 100) if n_pres else 0.0
    rec_when_mentioned = float(pres["own_recommended"].mean() * 100) if n_pres else 0.0
    rec_overall = float(df["own_recommended"].mean() * 100)
    cautious_pct = float((pres["own_stance"] == "Cautious / Concerns Raised").mean() * 100) if n_pres else 0.0
    neg_pct = float((pres["own_sentiment"] == "Negative").mean() * 100) if n_pres else 0.0
    fav_pct = float(((pres["own_sentiment"] == "Positive").sum() + 0.5 * (pres["own_sentiment"] == "Neutral").sum()) / n_pres * 100) if n_pres else 0.0

    def status_high(v: float, lo: float, hi: float) -> Tuple[str, str]:
        if v > hi:
            return "Strong", "green"
        if v >= lo:
            return "Moderate", "amber"
        return "Needs Attention", "red"

    def status_pos(v: float) -> Tuple[str, str]:
        if np.isnan(v):
            return "No Data", "gray"
        if v < 1.5:
            return "Strong", "green"
        if v <= 3.0:
            return "Moderate", "amber"
        return "Needs Attention", "red"

    return {
        "rows": n,
        "presence": {"value": round(presence_pct, 1), "status": status_high(presence_pct, 55, 75), "target": "Goal: >75%"},
        "brand_sov": {"value": round(sov_pct, 1), "status": status_high(sov_pct, 20, 30), "target": "Goal: >30%"},
        "pos1": {"value": round(pos1_pct, 1), "status": status_high(pos1_pct, 50, 70), "target": "Goal: >70%"},
        "avg_pos": {"value": round(avg_pos, 2) if not np.isnan(avg_pos) else None, "status": status_pos(avg_pos), "target": "Goal: <1.5"},
        "citation_sov": {"value": round(citation_sov_pct, 1), "status": status_high(citation_sov_pct, 1.0, 2.0), "target": "Goal: >2%"},
        "favorability": {"value": round(fav_pct, 1), "status": status_high(fav_pct, 50, 55), "target": "Goal: >55%"},
        "rec_overall": round(rec_overall, 1),
        "rec_when_mentioned": round(rec_when_mentioned, 1),
        "cautious_pct": round(cautious_pct, 1),
        "neg_pct": round(neg_pct, 1),
    }


def compute_simple_breakdown(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(group_col, dropna=False):
        n = len(g)
        pres = g[g["own_present"]]
        tot_m = int(g["total_tracked_mentions"].sum())
        own_m = int(g["own_mentions"].sum())
        rows.append({
            group_col: key,
            "Questions": n,
            "Visible (%)": round(g["own_present"].mean() * 100, 1) if n else 0.0,
            "Named First (%)": round(pres["own_pos1"].mean() * 100, 1) if len(pres) else 0.0,
            "Recommended (%)": round(g["own_recommended"].mean() * 100, 1) if n else 0.0,
            "Share of Voice (%)": round(own_m / tot_m * 100, 1) if tot_m else 0.0,
            "Concerns Raised (%)": round((pres["own_stance"] == "Cautious / Concerns Raised").mean() * 100, 1) if len(pres) else 0.0,
        })
    return pd.DataFrame(rows).sort_values("Visible (%)", ascending=False).reset_index(drop=True)
