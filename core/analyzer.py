"""Negation-aware brand visibility, recommendation tone, answer style, and fast slice aggregation."""
from __future__ import annotations

import json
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
) -> pd.DataFrame:
    """
    Single-pass row-level analysis storing per-row brand details as compact structured fields
    so ANY filtered slice (Date, Topic, Platform, Branded/Non-Branded) aggregates instantly
    without ever re-running regexes.
    """
    lexicons = load_json_config("lexicons.json")
    lang_lex = lexicons.get(language, lexicons["en"])

    neg_clean_re = re.compile(lang_lex.get("negated_clean_mask", r"(?!x)x"), re.IGNORECASE)
    rec_re = re.compile(lang_lex["recommendation"], re.IGNORECASE)
    cav_re = re.compile(lang_lex["caveat"], re.IGNORECASE)
    neg_re = re.compile(lang_lex["negative"], re.IGNORECASE)
    hedge_re = re.compile(lang_lex["hedging"], re.IGNORECASE)
    verdict_re = re.compile(lang_lex["verdict"], re.IGNORECASE)

    own_brand = brand_config["own_brand"]
    brand_pats = _compile_brand_patterns(brand_config["brands_map"])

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
    # Compact JSON per row: [{"b": name, "c": count, "r": rank, "s": stance}]
    row_brand_meta: List[str] = []

    word_counts = np.zeros(n, dtype=int)
    has_table = np.zeros(n, dtype=bool)
    has_bullets = np.zeros(n, dtype=bool)
    has_numbered = np.zeros(n, dtype=bool)
    has_headings = np.zeros(n, dtype=bool)
    has_hedging = np.zeros(n, dtype=bool)
    has_verdict = np.zeros(n, dtype=bool)

    bodies = out["clean_body"].fillna("").astype(str).tolist()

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
        row_records: List[Dict[str, Any]] = []
        own_row_stance = "Not Mentioned"
        own_row_sent = "Not Mentioned"

        for rank_idx, bname in enumerate(ordered_brands, start=1):
            bpat = brand_pats[bname]
            b_text_raw = " ".join(s for s in segs if bpat.search(s))
            # Mask negated clean claims ("sin perfume / fragrance-free") BEFORE checking caveats/negatives!
            b_text_masked = neg_clean_re.sub(" ", b_text_raw)

            is_rec = bool(rec_re.search(b_text_raw)) or (rank_idx == 1 and b_num and bool(rec_re.search(body[:350])))
            is_cav = bool(cav_re.search(b_text_masked))
            is_neg = bool(neg_re.search(b_text_masked))

            if is_neg:
                stance = "Cautious / Concerns Raised"
                sent = "Negative"
            elif is_rec and not is_cav:
                stance = "Strongly Recommended"
                sent = "Positive"
                row_rec_brands.append(bname)
            elif is_rec and is_cav:
                stance = "Recommended (With a 'But...')"
                sent = "Positive"
                row_rec_brands.append(bname)
            elif is_cav:
                stance = "Cautious / Concerns Raised"
                sent = "Neutral"
            else:
                stance = "Neutral Mention"
                sent = "Neutral"

            row_records.append({"b": bname, "c": row_counts[bname], "r": rank_idx, "s": stance})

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
        row_brand_meta.append(json.dumps(row_records, ensure_ascii=False))

        body_has_rec = bool(rec_re.search(body))
        if num_b == 0:
            arch = "Parenting Advice Only (No Brands)"
        elif num_b == 1 and own_present[i]:
            arch = f"Only {own_brand} Named"
        elif num_b == 1 and not own_present[i]:
            arch = "Single Competitor Pick (Without Us)"
        elif num_b >= 2 and body_has_rec and (b_bul or b_num or b_tbl):
            arch = "Shopping Shortlist ('Best For X')"
        elif num_b >= 2 and b_hdg_txt:
            arch = "Balanced Comparison ('Depends on Baby')"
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
    out["_brand_meta"] = row_brand_meta
    out["word_count"] = word_counts
    out["has_table"] = has_table
    out["has_bullets"] = has_bullets
    out["has_numbered"] = has_numbered
    out["has_headings"] = has_headings
    out["has_hedging"] = has_hedging
    out["has_verdict"] = has_verdict
    return out


def summarize_analyzed_slice(
    df: pd.DataFrame,
    brand_config: Dict[str, Any],
) -> Dict[str, pd.DataFrame]:
    """Instantly aggregate Brand Benchmark & Co-Mentions for any filtered slice (milliseconds!)."""
    if df.empty:
        return {"brand_benchmark": pd.DataFrame(), "comention_df": pd.DataFrame()}

    own_brand = brand_config["own_brand"]
    all_brands = list(brand_config["brands_map"].keys())
    role_map = brand_config["role_map"]
    n = len(df)

    b_pres: Counter = Counter()
    b_ment: Counter = Counter()
    b_pos: Dict[str, List[int]] = defaultdict(list)
    b_pos1: Counter = Counter()
    b_rec: Counter = Counter()
    b_stance: Dict[str, Counter] = {b: Counter() for b in all_brands}

    co_tot: Counter = Counter()
    co_bef: Counter = Counter()
    disp1: Counter = Counter()

    bnb_vals = df["Branded / Non-Branded"].tolist()
    meta_vals = df["_brand_meta"].tolist()

    for bnb, m_str in zip(bnb_vals, meta_vals):
        recs = json.loads(m_str)
        if not recs:
            continue
        own_rank = None
        for rec in recs:
            bn = rec["b"]
            if bn not in role_map:
                continue
            b_pres[bn] += 1
            b_ment[bn] += rec["c"]
            b_pos[bn].append(rec["r"])
            if rec["r"] == 1:
                b_pos1[bn] += 1
            st = rec["s"]
            b_stance[bn][st] += 1
            if st.startswith("Strongly") or st.startswith("Recommended"):
                b_rec[bn] += 1
            if bn == own_brand:
                own_rank = rec["r"]

        if own_rank is not None:
            for rec in recs:
                bn = rec["b"]
                if bn != own_brand and bn in role_map:
                    co_tot[bn] += 1
                    if rec["r"] < own_rank:
                        co_bef[bn] += 1

        if bnb == "Non-Branded" and recs[0]["b"] != own_brand:
            disp1[recs[0]["b"]] += 1

    tot_all_m = sum(b_ment.values())
    bench_rows = []
    for bn in all_brands:
        pc = b_pres[bn]
        mc = b_ment[bn]
        rc = b_rec[bn]
        sc = b_stance[bn]
        bench_rows.append({
            "Brand": bn,
            "Type": role_map.get(bn, "Competitor"),
            "Answers Mentioned": pc,
            "Mentioned In (%)": round(pc / n * 100, 1) if n else 0.0,
            "Share of Brand Voice (%)": round(mc / tot_all_m * 100, 1) if tot_all_m else 0.0,
            "Avg Order Named": round(float(np.mean(b_pos[bn])), 2) if b_pos[bn] else np.nan,
            "Named First (%)": round(b_pos1[bn] / pc * 100, 1) if pc else 0.0,
            "Recommended (% of All)": round(rc / n * 100, 1) if n else 0.0,
            "Recommended When Mentioned (%)": round(rc / pc * 100, 1) if pc else 0.0,
            "Strongly Recommended": sc["Strongly Recommended"],
            "Recommended (With a 'But...')": sc["Recommended (With a 'But...')"],
            "Cautious / Concerns Raised": sc["Cautious / Concerns Raised"],
            "Neutral Mention": sc["Neutral Mention"],
        })
    bench_df = pd.DataFrame(bench_rows).sort_values("Mentioned In (%)", ascending=False).reset_index(drop=True)

    own_tot = int(df["own_present"].sum())
    com_rows = []
    for bn in all_brands:
        if bn == own_brand:
            continue
        co = co_tot[bn]
        bf = co_bef[bn]
        dp = disp1[bn]
        if co > 0 or dp > 0:
            com_rows.append({
                "Competitor": bn,
                "Appears Alongside Us": co,
                "% of Our Answers": round(co / own_tot * 100, 1) if own_tot else 0.0,
                "Named BEFORE Us": bf,
                "Named Before Us (%)": round(bf / co * 100, 1) if co else 0.0,
                "Takes #1 Spot on Generic Questions": dp,
                "Recommended When Mentioned (%)": round(b_rec[bn] / b_pres[bn] * 100, 1) if b_pres[bn] else 0.0,
            })
    com_df = pd.DataFrame(com_rows).sort_values("Takes #1 Spot on Generic Questions", ascending=False).reset_index(drop=True) if com_rows else pd.DataFrame()
    return {"brand_benchmark": bench_df, "comention_df": com_df}


def compute_executive_kpis(df: pd.DataFrame, citation_sov_pct: float = 0.0) -> Dict[str, Any]:
    """Compute plain-English KPIs + Branded vs Generic sub-splits."""
    n = len(df)
    if n == 0:
        return {}

    pres_pct = float(df["own_present"].mean() * 100)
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

    # Branded vs Generic split for transparent context inside KPI cards
    nb = df[df["Branded / Non-Branded"] == "Non-Branded"]
    br = df[df["Branded / Non-Branded"] == "Branded"]
    nb_pres = round(float(nb["own_present"].mean() * 100), 1) if len(nb) else None
    br_pres = round(float(br["own_present"].mean() * 100), 1) if len(br) else None
    nb_pos1 = round(float(nb[nb["own_present"]]["own_pos1"].mean() * 100), 1) if len(nb[nb["own_present"]]) else None
    br_pos1 = round(float(br[br["own_present"]]["own_pos1"].mean() * 100), 1) if len(br[br["own_present"]]) else None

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
        "presence": {"value": round(pres_pct, 1), "status": status_high(pres_pct, 55, 75), "target": "Goal >75%", "nb": nb_pres, "br": br_pres},
        "brand_sov": {"value": round(sov_pct, 1), "status": status_high(sov_pct, 20, 30), "target": "Goal >30%"},
        "pos1": {"value": round(pos1_pct, 1), "status": status_high(pos1_pct, 50, 70), "target": "Goal >70%", "nb": nb_pos1, "br": br_pos1},
        "avg_pos": {"value": round(avg_pos, 2) if not np.isnan(avg_pos) else None, "status": status_pos(avg_pos), "target": "Goal <1.5"},
        "citation_sov": {"value": round(citation_sov_pct, 1), "status": status_high(citation_sov_pct, 1.0, 2.0), "target": "Goal >2%"},
        "favorability": {"value": round(fav_pct, 1), "status": status_high(fav_pct, 50, 55), "target": "Goal >55%"},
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
            "Answers": n,
            "Visible (%)": round(g["own_present"].mean() * 100, 1) if n else 0.0,
            "Named First (%)": round(pres["own_pos1"].mean() * 100, 1) if len(pres) else 0.0,
            "Recommended (%)": round(g["own_recommended"].mean() * 100, 1) if n else 0.0,
            "Share of Voice (%)": round(own_m / tot_m * 100, 1) if tot_m else 0.0,
            "Concerns Raised (%)": round((pres["own_stance"] == "Cautious / Concerns Raised").mean() * 100, 1) if len(pres) else 0.0,
        })
    return pd.DataFrame(rows).sort_values("Visible (%)", ascending=False).reset_index(drop=True)
