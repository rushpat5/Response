"""Response Forensics Engine — Deep qualitative & structural dissection of raw Nexus LLM answers."""
from __future__ import annotations

import html
import json
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from core.coverage import apply_like_for_like, detect_model_switches
from core.loader import load_json_config, normalize_text_key

SENT_SPLIT_RE = re.compile(r"(?:\n+|(?<=[\.\!\?])\s+)")
PARA_SPLIT_RE = re.compile(r"\n+")
URL_RE = re.compile(r"https?://[^\s\)\]>\"\'`]+")
TABLE_RE = re.compile(r"\n\|.*\|.*\n\|[\s\-:]+\|")
BULLET_RE = re.compile(r"(?m)^\s*[\*\-•]\s+")
NUM_LIST_RE = re.compile(r"(?m)^\s*\d+[\.\)]\s+")
HEADING_MD_RE = re.compile(r"(?m)^#{1,4}\s+")


def compile_brand_patterns(brands_map: Dict[str, List[str]]) -> Dict[str, re.Pattern]:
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


def _decode_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower().strip().split(":")[0]
        if netloc.startswith("www."):
            netloc = netloc[4:]
        if "xn--" in netloc:
            try:
                netloc = netloc.encode("ascii").decode("idna")
            except Exception:
                pass
        return netloc
    except Exception:
        return ""


def _extract_urls_and_domains(raw_resp: str, extra_cit: str = "") -> Tuple[List[str], List[str]]:
    blob = f"{raw_resp} {extra_cit}"
    urls = list(dict.fromkeys(u.rstrip(".,;:)]}>") for u in URL_RE.findall(blob)))
    doms: List[str] = []
    seen_d = set()
    for u in urls:
        d = _decode_domain(u)
        if d and "vertexaisearch.cloud.google.com" not in d and d not in seen_d:
            seen_d.add(d)
            doms.append(d)
    return urls, doms


def enrich_responses(
    df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str = "en",
    bcom_domains: Optional[List[str]] = None,
    sister_domains: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Single-pass forensic tagging of every LLM response:
    - Exact outcome bucket (Only Us / Contested #1 / Contested Behind Rival / Shutout / Educational 0 Brands)
    - AI Skepticism / Pushback detection + exact triggering sentence
    - Brand recommendation / caveat stance (negation-safe)
    - Deduplicated cited domains & URLs per row (for URL diffs and Kingmaker/Blocker forensics)
    - Structural style (words, tables, lists, headings, hedging)
    """
    lexicons = load_json_config("lexicons.json")
    lang_lex = lexicons.get(language, lexicons["en"])

    neg_clean_re = re.compile(lang_lex.get("negated_clean_mask", r"(?!x)x"), re.IGNORECASE)
    rec_re = re.compile(lang_lex["recommendation"], re.IGNORECASE)
    cav_re = re.compile(lang_lex["caveat"], re.IGNORECASE)
    neg_re = re.compile(lang_lex["negative"], re.IGNORECASE)
    hedge_re = re.compile(lang_lex["hedging"], re.IGNORECASE)
    skep_re = re.compile(lang_lex.get("skepticism", lang_lex["hedging"]), re.IGNORECASE)

    own_brand = brand_config["own_brand"]
    bcom_set = {d.lower().replace("www.", "").strip() for d in (bcom_domains or []) if d}
    sister_set = {d.lower().replace("www.", "").strip() for d in (sister_domains or []) if d}
    role_map = brand_config["role_map"]
    brand_pats = compile_brand_patterns(brand_config["brands_map"])

    out = df.copy().reset_index(drop=True)
    n = len(out)

    own_present = np.zeros(n, dtype=bool)
    own_rank = np.full(n, np.nan, dtype=float)
    own_pos1 = np.zeros(n, dtype=bool)
    own_recommended = np.zeros(n, dtype=bool)
    has_comp = np.zeros(n, dtype=bool)
    has_skepticism = np.zeros(n, dtype=bool)
    bcom_cited = np.zeros(n, dtype=bool)
    sister_cited = np.zeros(n, dtype=bool)
    mc_quadrant_col: List[str] = []

    own_stance: List[str] = []
    outcome_col: List[str] = []
    first_brand_col: List[str] = []
    brands_found_col: List[str] = []
    comps_found_col: List[str] = []
    skepticism_snippet_col: List[str] = []
    cited_domains_col: List[str] = []
    cited_urls_col: List[str] = []

    word_counts = np.zeros(n, dtype=int)
    has_table = np.zeros(n, dtype=bool)
    has_bullets = np.zeros(n, dtype=bool)
    has_numbered = np.zeros(n, dtype=bool)
    has_headings = np.zeros(n, dtype=bool)
    has_hedging = np.zeros(n, dtype=bool)

    bodies = out["clean_body"].fillna("").astype(str).tolist()
    raw_resps = out["LLM Response"].fillna("").astype(str).tolist()
    extra_cits = out["Extra_Citations"].fillna("").astype(str).tolist() if "Extra_Citations" in out.columns else [""] * n

    for i, body in enumerate(bodies):
        word_counts[i] = len(body.split())
        has_table[i] = bool(TABLE_RE.search(body))
        has_bullets[i] = bool(BULLET_RE.search(body))
        has_numbered[i] = bool(NUM_LIST_RE.search(body))
        has_headings[i] = bool(HEADING_MD_RE.search(body))
        has_hedging[i] = bool(hedge_re.search(body))

        # Cited URLs & Domains per row
        urls, doms = _extract_urls_and_domains(raw_resps[i], extra_cits[i])
        cited_domains_col.append("|".join(doms))
        cited_urls_col.append("|".join(urls[:40]))
        is_bcom_c = any(any(d == b or d.endswith("." + b) for b in bcom_set) for d in doms) if bcom_set else False
        is_sis_c = any(any(d == s or d.endswith("." + s) for s in sister_set) for d in doms) if sister_set else False
        bcom_cited[i] = is_bcom_c
        sister_cited[i] = is_sis_c

        # Brand mentions in order of appearance
        first_offsets: Dict[str, int] = {}
        for bname, bpat in brand_pats.items():
            m = bpat.search(body)
            if m:
                first_offsets[bname] = m.start()

        ordered = [b for b, _ in sorted(first_offsets.items(), key=lambda x: x[1])]
        comps = [b for b in ordered if role_map.get(b) == "Competitor"]

        brands_found_col.append(", ".join(ordered))
        comps_found_col.append(", ".join(comps))
        first_brand_col.append(ordered[0] if ordered else "")
        has_comp[i] = len(comps) > 0

        segs = [s.strip() for s in SENT_SPLIT_RE.split(body) if len(s.strip()) >= 15]

        # AI Skepticism / Pushback check (extract exact sentence!)
        skep_sent = ""
        for s in segs:
            if skep_re.search(s):
                skep_sent = s[:300]
                break
        has_skepticism[i] = bool(skep_sent)
        skepticism_snippet_col.append(skep_sent)

        # Own-brand rank & stance
        if own_brand in first_offsets:
            rk = ordered.index(own_brand) + 1
            own_present[i] = True
            own_rank[i] = float(rk)
            own_pos1[i] = (rk == 1)

            own_pat = brand_pats[own_brand]
            b_raw = " ".join(s for s in segs if own_pat.search(s))
            b_masked = neg_clean_re.sub(" ", b_raw)

            is_rec = bool(rec_re.search(b_raw)) or (rk == 1 and has_numbered[i] and bool(rec_re.search(body[:350])))
            is_cav = bool(cav_re.search(b_masked))
            is_neg = bool(neg_re.search(b_masked))

            if is_neg:
                st_lbl = "Cautioned / Negative"
            elif is_rec and not is_cav:
                st_lbl = "Recommended"
                own_recommended[i] = True
            elif is_rec and is_cav:
                st_lbl = "Recommended (With Caveat)"
                own_recommended[i] = True
            elif has_skepticism[i]:
                st_lbl = "Skeptical / Pushback"
            elif is_cav:
                st_lbl = "Caveat / Price or Ingredient Note"
            else:
                st_lbl = "Neutral Mention"
            own_stance.append(st_lbl)
        else:
            own_stance.append("Not Mentioned")

        # Exact Response Outcome Bucket (drives Sub-Topic Battleground)
        if not own_present[i] and not has_comp[i]:
            outcome_col.append("Educational Only (0 Brands)")
        elif not own_present[i] and has_comp[i]:
            outcome_col.append("Shutout (Competitors Only)")
        elif own_present[i] and not has_comp[i]:
            outcome_col.append(f"Exclusive ({own_brand} Only)")
        elif own_pos1[i]:
            outcome_col.append("Contested — We're Named #1")
        else:
            outcome_col.append("Contested — Behind Competitor")

        # Kevin Indig / Semrush Mention vs. Citation Quadrant
        if own_present[i] and bcom_cited[i]:
            mc_quadrant_col.append("Named + Site Cited (Gold)")
        elif own_present[i] and not bcom_cited[i]:
            mc_quadrant_col.append("Named Only (3PP-Driven)")
        elif (not own_present[i]) and bcom_cited[i]:
            mc_quadrant_col.append("Ghost Citation (Site Cited, Not Named)")
        else:
            mc_quadrant_col.append("Neither Named Nor Cited")

    out["own_present"] = own_present
    out["own_rank"] = own_rank
    out["own_pos1"] = own_pos1
    out["own_recommended"] = own_recommended
    out["has_comp"] = has_comp
    out["has_skepticism"] = has_skepticism
    out["skepticism_snippet"] = skepticism_snippet_col
    out["own_stance"] = own_stance
    out["outcome"] = outcome_col
    out["first_brand"] = first_brand_col
    out["brands_found"] = brands_found_col
    out["comps_found"] = comps_found_col
    out["cited_domains"] = cited_domains_col
    out["cited_urls"] = cited_urls_col
    out["bcom_cited"] = bcom_cited
    out["sister_cited"] = sister_cited
    out["mc_quadrant"] = mc_quadrant_col
    out["word_count"] = word_counts
    out["has_table"] = has_table
    out["has_bullets"] = has_bullets
    out["has_numbered"] = has_numbered
    out["has_headings"] = has_headings
    out["has_hedging"] = has_hedging
    return out


# =============================================================================
# LENS 1: SUB-TOPIC BATTLEGROUND & 0/N TO N/N PROMPT DIAGNOSIS
# =============================================================================
def build_subtopic_battleground(nb_df: pd.DataFrame) -> pd.DataFrame:
    """Break Non-Branded answers down by Topic + Sub-topic to pinpoint exact shutouts."""
    if nb_df.empty:
        return pd.DataFrame()

    rows = []
    for (topic, subtopic), g in nb_df.groupby(["Topic", "Sub-topic"]):
        n = len(g)
        shutout_g = g[g["outcome"] == "Shutout (Competitors Only)"]
        behind_g = g[g["outcome"] == "Contested — Behind Competitor"]
        win1_g = g[g["outcome"].str.startswith(("Exclusive", "Contested — We're Named #1"))]
        edu_g = g[g["outcome"] == "Educational Only (0 Brands)"]

        # Top rivals shutting us out or beating us here
        loss_g = g[g["outcome"].isin(["Shutout (Competitors Only)", "Contested — Behind Competitor"])]
        rival_c: Counter = Counter()
        for cs in loss_g["comps_found"]:
            for c in [x.strip() for x in cs.split(",") if x.strip()]:
                rival_c[c] += 1
        top_rivals = ", ".join(f"{k} ({v})" for k, v in rival_c.most_common(3)) or "—"

        rows.append({
            "Topic": topic,
            "Sub-topic": subtopic,
            "Answers": n,
            "Shutout % (0 Us, Rivals Win)": round(len(shutout_g) / n * 100, 1),
            "Behind Rival %": round(len(behind_g) / n * 100, 1),
            "We Win #1 / Exclusive %": round(len(win1_g) / n * 100, 1),
            "Educational (0 Brands) %": round(len(edu_g) / n * 100, 1),
            "Top Rivals Beating Us": top_rivals,
        })
    return pd.DataFrame(rows).sort_values(["Shutout % (0 Us, Rivals Win)", "Behind Rival %"], ascending=[False, False]).reset_index(drop=True)


def build_prompt_action_queue(nb_df: pd.DataFrame) -> pd.DataFrame:
    """
    Score every Non-Branded prompt across all AI platforms (e.g., 0/6 to 6/6 platforms won)
    to surface Total Shutouts and Winnable Split Prompts (where some platforms love us and others don't).
    """
    if nb_df.empty:
        return pd.DataFrame()

    rows = []
    for pkey, g in nb_df.groupby("Prompt_Key"):
        g_u = g.drop_duplicates(subset=["AI Platform"])
        n_plats = len(g_u)
        won_plats = sorted(g_u.loc[g_u["own_present"], "AI Platform"].tolist())
        lost_to_comp_plats = sorted(g_u.loc[(~g_u["own_present"]) & (g_u["has_comp"]), "AI Platform"].tolist())
        edu_plats = sorted(g_u.loc[(~g_u["own_present"]) & (~g_u["has_comp"]), "AI Platform"].tolist())

        # Count top competitor taking #1 on losing/contested platforms
        leader_c = Counter(g_u.loc[~g_u["own_pos1"] & (g_u["first_brand"] != ""), "first_brand"])
        top_leader = leader_c.most_common(1)[0][0] if leader_c else "—"

        if len(won_plats) == 0 and len(lost_to_comp_plats) >= 2:
            bucket = "Total Shutout (0 Platforms)"
        elif len(won_plats) == 0 and len(lost_to_comp_plats) <= 1:
            bucket = "Pure Educational (No Brand Race)"
        elif len(won_plats) > 0 and len(lost_to_comp_plats) >= 1:
            bucket = "Winnable Split (Platform Gap)"
        elif len(won_plats) == n_plats:
            bucket = "Full Sweep (All Platforms)"
        else:
            bucket = "Partial Visibility (Rest Educational)"

        rows.append({
            "Prompt_Key": pkey,
            "Bucket": bucket,
            "Topic": g_u["Topic"].iloc[0],
            "Sub-topic": g_u["Sub-topic"].iloc[0],
            "Prompt (English)": g_u["Prompt (English)"].iloc[0],
            "Local Prompt": g_u["Prompt"].iloc[0],
            "Our Platforms": f"{len(won_plats)}/{n_plats}",
            "Won_Count": len(won_plats),
            "Rival_Shutout_Count": len(lost_to_comp_plats),
            "Winning Platforms": ", ".join(won_plats) or "None",
            "Lost to Rival On": ", ".join(lost_to_comp_plats) or "None",
            "Top Rival Leader": top_leader,
        })

    qdf = pd.DataFrame(rows)
    order = {
        "Total Shutout (0 Platforms)": 0,
        "Winnable Split (Platform Gap)": 1,
        "Partial Visibility (Rest Educational)": 2,
        "Full Sweep (All Platforms)": 3,
        "Pure Educational (No Brand Race)": 4,
    }
    qdf["_o"] = qdf["Bucket"].map(order).fillna(5)
    return qdf.sort_values(["_o", "Rival_Shutout_Count", "Won_Count"], ascending=[True, False, True]).drop(columns=["_o"]).reset_index(drop=True)


# =============================================================================
# LENS 2 & 3: CONCRETE PROOF-POINT AUDIT & SAME-PROMPT US-VS-RIVAL EXTRACTOR
# =============================================================================
def build_proof_point_audit(
    df: pd.DataFrame,
    brand_config: Dict[str, Any],
    language: str = "en",
    top_n_brands: int = 8,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], List[Dict[str, str]]]]:
    """
    Extract concrete verifiable proof points (consumer lab tests, certifications, 0% claims,
    lotion/perfume friction, 12h dryness, wetness indicator, hospital backing, price friction)
    for Own Brand vs Top Rivals, returning both the matrix and clickable verbatim quotes per cell!
    """
    lexicons = load_json_config("lexicons.json")
    lang_lex = lexicons.get(language, lexicons["en"])
    neg_clean_re = re.compile(lang_lex.get("negated_clean_mask", r"(?!x)x"), re.IGNORECASE)
    pp_cfg = lang_lex.get("proof_points", lexicons["en"]["proof_points"])
    pp_pats = {k: re.compile(v, re.IGNORECASE) for k, v in pp_cfg.items()}

    brand_pats = compile_brand_patterns(brand_config["brands_map"])
    brand_sent_counts: Counter = Counter()
    brand_pp_hits: Dict[str, Counter] = {b: Counter() for b in brand_pats}
    evidence_quotes: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)

    for _, row in df.iterrows():
        body = str(row["clean_body"])
        plat = str(row["AI Platform"])
        topic = str(row["Topic"])
        prompt_en = str(row["Prompt (English)"])
        segs = [s.strip() for s in SENT_SPLIT_RE.split(body) if len(s.strip()) >= 20]
        for seg in segs:
            matched_brands = [bn for bn, bp in brand_pats.items() if bp.search(seg)]
            if not matched_brands:
                continue
            seg_masked = neg_clean_re.sub(" ", seg)
            hit_pps = []
            for pp_name, pp_re in pp_pats.items():
                # Negation-safe check on "Contains Lotion / Perfume / Petrolatum"
                target = seg_masked if "Contains Lotion" in pp_name else seg
                if pp_re.search(target):
                    hit_pps.append(pp_name)
            for bn in matched_brands:
                brand_sent_counts[bn] += 1
                for pp_name in hit_pps:
                    brand_pp_hits[bn][pp_name] += 1
                    if len(evidence_quotes[(bn, pp_name)]) < 25:
                        evidence_quotes[(bn, pp_name)].append({
                            "Platform": plat,
                            "Topic": topic,
                            "Prompt": prompt_en,
                            "Quote": seg[:320],
                        })

    own_brand = brand_config["own_brand"]
    rows = []
    for bn, tot in brand_sent_counts.items():
        if tot < 5 and bn != own_brand:
            continue
        r: Dict[str, Any] = {
            "Brand": bn,
            "Role": brand_config["role_map"].get(bn, "Competitor"),
            "Sentences": tot,
        }
        for pp_name in pp_pats:
            r[pp_name] = round(brand_pp_hits[bn][pp_name] / tot * 100, 1) if tot else 0.0
        rows.append(r)

    if not rows:
        return pd.DataFrame(), evidence_quotes
    mat = pd.DataFrame(rows)
    mat["_own"] = (mat["Brand"] == own_brand).astype(int)
    mat = mat.sort_values(["_own", "Sentences"], ascending=[False, False]).drop(columns=["_own"]).head(top_n_brands).reset_index(drop=True)
    return mat, evidence_quotes


def extract_same_prompt_us_vs_rival(
    df: pd.DataFrame,
    brand_config: Dict[str, Any],
    rival_brand: str,
    max_pairs: int = 80,
) -> pd.DataFrame:
    """
    Find AI answers where BOTH Own Brand and `rival_brand` appear in the EXACT SAME response,
    and extract the exact bullet/paragraph AI wrote about Us vs. what AI wrote about the Rival!
    """
    own_brand = brand_config["own_brand"]
    bpats = compile_brand_patterns(brand_config["brands_map"])
    if own_brand not in bpats or rival_brand not in bpats:
        return pd.DataFrame()

    own_re = bpats[own_brand]
    riv_re = bpats[rival_brand]

    # Filter rows containing both brands
    both_mask = df["own_present"] & df["brands_found"].str.contains(re.escape(rival_brand), case=False, na=False)
    sub = df[both_mask].copy()
    if sub.empty:
        return pd.DataFrame()

    rows = []
    for _, r in sub.head(max_pairs * 2).iterrows():
        body = str(r["clean_body"])
        paras = [p.strip() for p in PARA_SPLIT_RE.split(body) if len(p.strip()) >= 15]
        own_lines = [p for p in paras if own_re.search(p)]
        riv_lines = [p for p in paras if riv_re.search(p)]
        if not own_lines or not riv_lines:
            continue

        # Who was named first?
        m_o = own_re.search(body)
        m_r = riv_re.search(body)
        who_first = own_brand if (m_o and m_r and m_o.start() < m_r.start()) else rival_brand

        rows.append({
            "Date": r["Date_str"],
            "AI Platform": r["AI Platform"],
            "Topic": r["Topic"],
            "Sub-topic": r["Sub-topic"],
            "Branded / Non-Branded": r["Branded / Non-Branded"],
            "Prompt (English)": r["Prompt (English)"],
            "Named First": who_first,
            f"What AI Said About {own_brand}": "\n".join(own_lines[:3])[:700],
            f"What AI Said About {rival_brand}": "\n".join(riv_lines[:3])[:700],
            "full_body": body,
            "cited_domains": r["cited_domains"],
        })
        if len(rows) >= max_pairs:
            break

    return pd.DataFrame(rows)


# =============================================================================
# LENS 4: BEFORE VS. AFTER RESPONSE DIFF + CITED URL DIFF
# =============================================================================
def compute_forensic_run_diff(
    df: pd.DataFrame,
    date_a: str,
    date_b: str,
    fair_l4l: bool = True,
) -> Dict[str, Any]:
    """Compare Run A vs Run B on exact same prompts, including Cited URL Diff (Dropped vs New URLs!)."""
    if fair_l4l:
        comp_df, meta = apply_like_for_like(df, [date_a, date_b], strict_platform_match=True)
    else:
        comp_df = df[df["Date_str"].isin([date_a, date_b])].copy()
        meta = {"enabled": False, "raw_rows": len(comp_df), "l4l_rows": len(comp_df), "common_prompts": int(comp_df["Prompt_Key"].nunique()), "dropped_rows": 0}

    df_a = comp_df[comp_df["Date_str"] == date_a].copy()
    df_b = comp_df[comp_df["Date_str"] == date_b].copy()
    model_switches = detect_model_switches(comp_df)

    # Platform Behavior Shift Table (How AI style & outcomes shifted)
    plat_rows = []
    for plat in sorted(comp_df["AI Platform"].unique()):
        ga, gb = df_a[df_a["AI Platform"] == plat], df_b[df_b["AI Platform"] == plat]
        if ga.empty or gb.empty:
            continue
        mod_a, mod_b = ga["Model"].value_counts().index[0], gb["Model"].value_counts().index[0]
        plat_rows.append({
            "AI Platform": plat,
            "Model Change": f"{mod_a} → {mod_b}" if mod_a != mod_b else f"Same ({mod_b})",
            f"Avg Words ({date_a}→{date_b})": f"{ga['word_count'].mean():.0f} → {gb['word_count'].mean():.0f}",
            f"Tables % ({date_a}→{date_b})": f"{ga['has_table'].mean()*100:.1f}% → {gb['has_table'].mean()*100:.1f}%",
            f"Educational 0-Brand % ({date_a}→{date_b})": f"{(ga['outcome']=='Educational Only (0 Brands)').mean()*100:.1f}% → {(gb['outcome']=='Educational Only (0 Brands)').mean()*100:.1f}%",
            f"Shutout % ({date_a}→{date_b})": f"{(ga['outcome']=='Shutout (Competitors Only)').mean()*100:.1f}% → {(gb['outcome']=='Shutout (Competitors Only)').mean()*100:.1f}%",
            f"Pushback % ({date_a}→{date_b})": f"{ga['has_skepticism'].mean()*100:.1f}% → {gb['has_skepticism'].mean()*100:.1f}%",
        })

    # Exact paired prompts with URL Diff!
    key_cols = ["Prompt_Key", "AI Platform"]
    keep_a = key_cols + ["Topic", "Sub-topic", "Branded / Non-Branded", "Prompt", "Prompt (English)", "Model", "own_present", "own_pos1", "own_stance", "outcome", "first_brand", "comps_found", "word_count", "cited_domains", "cited_urls", "clean_body"]
    keep_b = key_cols + ["Model", "own_present", "own_pos1", "own_stance", "outcome", "first_brand", "comps_found", "word_count", "cited_domains", "cited_urls", "clean_body"]
    paired = pd.merge(
        df_a.drop_duplicates(subset=key_cols)[keep_a],
        df_b.drop_duplicates(subset=key_cols)[keep_b],
        on=key_cols,
        suffixes=("_A", "_B"),
        how="inner",
    )

    if not paired.empty:
        shifts, dom_added, dom_dropped = [], [], []
        for r in paired.itertuples():
            pa, pb = bool(r.own_present_A), bool(r.own_present_B)
            if not pa and pb:
                shifts.append("Started Mentioning Us (Gain)")
            elif pa and not pb:
                shifts.append("Stopped Mentioning Us (Loss)")
            elif pa and pb and not r.own_pos1_A and r.own_pos1_B:
                shifts.append("Moved Up to #1")
            elif pa and pb and r.own_pos1_A and not r.own_pos1_B:
                shifts.append("Displaced from #1")
            elif r.own_stance_A != r.own_stance_B:
                shifts.append(f"Tone Changed ({r.own_stance_A} → {r.own_stance_B})")
            elif r.outcome_A != r.outcome_B:
                shifts.append("Answer Type Shifted")
            else:
                shifts.append("Unchanged")

            da_set = set(x for x in str(r.cited_domains_A).split("|") if x)
            db_set = set(x for x in str(r.cited_domains_B).split("|") if x)
            dom_added.append(", ".join(sorted(db_set - da_set)[:8]) or "—")
            dom_dropped.append(", ".join(sorted(da_set - db_set)[:8]) or "—")

        paired["Shift_Type"] = shifts
        paired["New Domains Cited"] = dom_added
        paired["Domains Dropped"] = dom_dropped
        paired["Word_Delta"] = paired["word_count_B"] - paired["word_count_A"]

    return {
        "meta": meta,
        "date_a": date_a,
        "date_b": date_b,
        "model_switches": model_switches,
        "platform_behavior_shift": pd.DataFrame(plat_rows),
        "paired_diffs": paired,
    }


# =============================================================================
# LENS 5: KINGMAKER VS. BLOCKER 3PP SOURCE FORENSICS
# =============================================================================
def build_kingmaker_blocker_sources(
    nb_df: pd.DataFrame,
    bcom_domains: List[str],
    sister_domains: List[str],
    competitor_names: List[str],
    min_nb_rows: int = 5,
) -> Dict[str, pd.DataFrame]:
    """
    On Non-Branded prompts where at least one brand is named, compute our Brand Win Rate
    for every cited domain — separating Kingmakers (when cited, we win) from Blockers (when cited, rivals shut us out).
    """
    if nb_df.empty:
        return {"kingmakers": pd.DataFrame(), "blockers": pd.DataFrame(), "blocker_urls": pd.DataFrame()}

    bcom_set = {d.lower().replace("www.", "").strip() for d in bcom_domains if d}
    sister_set = {d.lower().replace("www.", "").strip() for d in sister_domains if d}
    comp_toks = [re.sub(r"[^a-z0-9]", "", normalize_text_key(c)) for c in competitor_names if len(re.sub(r"[^a-z0-9]", "", normalize_text_key(c))) >= 4]

    def _bucket(dom: str) -> str:
        if any(dom == b or dom.endswith("." + b) for b in bcom_set):
            return "Our Website (B.com)"
        if any(dom == s or dom.endswith("." + s) for s in sister_set):
            return "Global / Sister P&G"
        flat = re.sub(r"[^a-z0-9]", "", dom.split(".")[0])
        if any(t in flat for t in comp_toks):
            return "Competitor Website"
        return "3rd-Party Site (3PP)"

    # Only rows where brands are actually competing (Own Present OR Competitor Shutout)
    brand_race = nb_df[nb_df["own_present"] | nb_df["has_comp"]]
    dom_win: Counter = Counter()
    dom_shut: Counter = Counter()
    dom_topics: Dict[str, Counter] = defaultdict(Counter)
    dom_rivals: Dict[str, Counter] = defaultdict(Counter)

    url_shut: Counter = Counter()
    url_meta: Dict[str, Dict[str, Any]] = {}

    for _, r in brand_race.iterrows():
        doms = [d for d in str(r["cited_domains"]).split("|") if d]
        urls = [u for u in str(r["cited_urls"]).split("|") if u]
        is_win = bool(r["own_present"])
        topic = str(r["Topic"])
        subtopic = str(r["Sub-topic"])
        comps = [c.strip() for c in str(r["comps_found"]).split(",") if c.strip()]

        for d in doms:
            dom_topics[d][topic] += 1
            if is_win:
                dom_win[d] += 1
            else:
                dom_shut[d] += 1
                for c in comps:
                    dom_rivals[d][c] += 1

        if not is_win:
            for u in urls:
                d = _decode_domain(u)
                if d and _bucket(d) == "3rd-Party Site (3PP)":
                    url_shut[u] += 1
                    if u not in url_meta:
                        url_meta[u] = {"Domain": d, "Topic": topic, "Sub-topic": subtopic, "Rivals": Counter()}
                    for c in comps:
                        url_meta[u]["Rivals"][c] += 1

    all_d = set(dom_win) | set(dom_shut)
    rows = []
    for d in all_d:
        w, s = dom_win[d], dom_shut[d]
        tot = w + s
        if tot < min_nb_rows:
            continue
        bkt = _bucket(d)
        if bkt != "3rd-Party Site (3PP)":
            continue
        top_riv = ", ".join(k for k, _ in dom_rivals[d].most_common(2)) or "—"
        rows.append({
            "Domain": d,
            "Answers Where We Win": w,
            "Answers Where Rivals Shut Us Out": s,
            "Our Win Rate %": round(w / tot * 100, 1),
            "Main Topic": dom_topics[d].most_common(1)[0][0] if dom_topics[d] else "",
            "Rivals Benefiting": top_riv,
        })

    all_3pp = pd.DataFrame(rows)
    if all_3pp.empty:
        kingmakers, blockers = pd.DataFrame(), pd.DataFrame()
    else:
        kingmakers = all_3pp.sort_values(["Our Win Rate %", "Answers Where We Win"], ascending=[False, False]).head(20).reset_index(drop=True)
        blockers = all_3pp[all_3pp["Answers Where Rivals Shut Us Out"] >= 3].sort_values(["Our Win Rate %", "Answers Where Rivals Shut Us Out"], ascending=[True, False]).head(20).reset_index(drop=True)

    url_rows = []
    for u, cnt in url_shut.most_common(50):
        m = url_meta[u]
        url_rows.append({
            "Domain": m["Domain"],
            "Shutout Answers Citing This URL": cnt,
            "Topic": m["Topic"],
            "Sub-topic": m["Sub-topic"],
            "Rivals Recommended": ", ".join(k for k, _ in m["Rivals"].most_common(3)),
            "URL": u,
        })
    blocker_urls = pd.DataFrame(url_rows)
    return {"kingmakers": kingmakers, "blockers": blockers, "blocker_urls": blocker_urls}



# =============================================================================
# RESEARCH-BACKED GEO MODULES (SparkToro Volatility, Semrush Ghost Citations, Engine DNA)
# =============================================================================
def build_multirun_stability(
    all_dates_nb_df: pd.DataFrame,
    max_recent_runs: int = 5,
    min_runs_required: int = 3,
) -> Dict[str, Any]:
    """
    SparkToro / Rand Fishkin (2026) Multi-Run Consistency Engine:
    Single-run AI rankings fluctuate wildly (<1% identical lists). Across 3+ runs,
    separates 'Structural Competitor Losses' from 'Volatile / Coin-Flip' LLM noise
    and 'Rock-Solid Wins'.
    """
    dates = sorted(all_dates_nb_df["Date_str"].unique().tolist())
    if len(dates) < min_runs_required or all_dates_nb_df.empty:
        return {"enabled": False, "runs_used": dates, "summary": pd.DataFrame(), "pairs": pd.DataFrame(), "subtopic_stability": pd.DataFrame()}

    use_dates = dates[-max_recent_runs:]
    sub = all_dates_nb_df[all_dates_nb_df["Date_str"].isin(use_dates)].copy()

    pairs = sub.groupby(["Prompt_Key", "Topic", "Sub-topic", "Prompt (English)", "AI Platform"]).agg(
        Runs=("own_present", "size"),
        Wins=("own_present", "sum"),
        Shutouts=("outcome", lambda s: int((s == "Shutout (Competitors Only)").sum())),
    ).reset_index()
    pairs = pairs[pairs["Runs"] >= min_runs_required].copy()
    if pairs.empty:
        return {"enabled": False, "runs_used": use_dates, "summary": pd.DataFrame(), "pairs": pd.DataFrame(), "subtopic_stability": pd.DataFrame()}

    pairs["Win_Rate_Pct"] = (pairs["Wins"] / pairs["Runs"] * 100).round(1)

    def _classify(r: pd.Series) -> str:
        if r["Win_Rate_Pct"] >= 80.0:
            return "Rock-Solid Win (80–100%)"
        if r["Win_Rate_Pct"] >= 20.0:
            return "Volatile / Coin-Flip (20–79%)"
        if r["Shutouts"] >= r["Runs"] * 0.5:
            return "Structural Competitor Loss (0–19%)"
        return "Consistently Advice-Only (0–19%)"

    pairs["Stability"] = pairs.apply(_classify, axis=1)

    # Platform-level volatility summary
    plat_stab = (pd.crosstab(pairs["AI Platform"], pairs["Stability"], normalize="index") * 100).round(1).reset_index()

    # Sub-topic structural loss vs volatile breakdown
    sub_stab = pairs.groupby(["Topic", "Sub-topic"]).agg(
        Tracked_Pairs=("Runs", "size"),
        Structural_Losses=("Stability", lambda s: int((s == "Structural Competitor Loss (0–19%)").sum())),
        Volatile_Pairs=("Stability", lambda s: int((s == "Volatile / Coin-Flip (20–79%)").sum())),
        Rock_Solid_Wins=("Stability", lambda s: int((s == "Rock-Solid Win (80–100%)").sum())),
    ).reset_index()

    return {
        "enabled": True,
        "runs_used": use_dates,
        "summary": plat_stab,
        "pairs": pairs.sort_values(["Stability", "Shutouts"], ascending=[False, False]).reset_index(drop=True),
        "subtopic_stability": sub_stab,
    }


def build_ghost_citation_audit(nb_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Kevin Indig / Semrush (June 2026) & Drew Garrett (Dec 2026) Mention vs. Citation Audit:
    Separates Gold (Named + Site Cited), Ghost Citations (Site Cited, Brand NOT Named!),
    and 3PP-Driven Mentions (Named without B.com link), by AI Platform and Search Intent.
    """
    if nb_df.empty or "mc_quadrant" not in nb_df.columns:
        return {"counts": {}, "by_platform": pd.DataFrame(), "by_intent": pd.DataFrame(), "ghost_rows": pd.DataFrame()}

    counts = nb_df["mc_quadrant"].value_counts().to_dict()
    by_plat = pd.crosstab(nb_df["AI Platform"], nb_df["mc_quadrant"]).reset_index()
    by_intent = (pd.crosstab(nb_df["Search Intent"], nb_df["mc_quadrant"], normalize="index") * 100).round(1).reset_index()
    ghost_rows = nb_df[nb_df["mc_quadrant"] == "Ghost Citation (Site Cited, Not Named)"].copy().reset_index(drop=True)

    return {
        "counts": counts,
        "by_platform": by_plat,
        "by_intent": by_intent,
        "ghost_rows": ghost_rows,
    }


def _classify_url_content_type(url: str, dom: str) -> str:
    u = url.lower()
    if any(x in dom for x in ("youtube.com", "youtu.be", "instagram.com", "tiktok.com", "facebook.com", "pinterest.")):
        return "Social & Video"
    if any(x in dom for x in ("reddit.com", "mumsnet.com", "netmums.com", "whattoexpect.com", "babycenter.", "enfemenino.", "quora.com")) or "/forum" in u or "/foro" in u:
        return "Forums & Communities"
    if any(x in dom for x in ("amazon.", "mercadona.", "carrefour.", "walmart.", "boots.com", "tesco.com", "asda.com", "aldi.", "lidl.", "atida.", "dosfarma.", "farmaciasdirect.", "promofarma.", "idealo.", "alcampo.", "elcorteingles.", "dm.de", "rossmann.", "empik.", "emag.")):
        return "Retailers & Pharmacies"
    if any(x in dom for x in (".gov", ".gob.", ".edu", "nhs.uk", "who.int", "aeped.", "healthychildren.org", "mayoclinic.org", "kidshealth.org", "ocu.org", "which.co.uk", "oekotest.", "test.de", "60millions", "quechoisir.", "anses.", "unicef.")):
        return "Medical, Gov & Lab Testing"
    if any(k in u for k in ("mejor", "best", "comparativ", "ranking", "top-", "vs-", "vergleich", "test", "review", "analisis", "opiniones", "meilleur", "najlepsz", "cel-mai-bun")):
        return "Ranked Lists & Comparisons"
    return "Editorial & Parenting Blogs"


URL_YEAR_RE = re.compile(r"/(20(?:1\d|2\d))(?:/|-)")


def build_engine_source_dna(nb_df: pd.DataFrame, stale_cutoff_year: int = 2023) -> Dict[str, pd.DataFrame]:
    """
    Aleyda Solis / Kevin Indig / Ahrefs Engine-Specific Source DNA:
    Different AI engines draw from completely different source ecosystems.
    Also detects stale URLs (dated <= 2023) still actively cited by AI (Seer Interactive freshness rule).
    """
    if nb_df.empty:
        return {"engine_dna": pd.DataFrame(), "content_mix": pd.DataFrame(), "stale_urls": pd.DataFrame()}

    ctype_by_plat: Dict[str, Counter] = defaultdict(Counter)
    dom_by_plat: Dict[str, Counter] = defaultdict(Counter)
    stale_counter: Counter = Counter()
    stale_meta: Dict[str, Dict[str, Any]] = {}

    for _, r in nb_df.iterrows():
        plat = str(r["AI Platform"])
        topic = str(r["Topic"])
        own_p = bool(r["own_present"])
        urls = [u for u in str(r["cited_urls"]).split("|") if u]
        for u in urls:
            d = _decode_domain(u)
            if not d or "vertexaisearch.cloud.google.com" in d:
                continue
            ct = _classify_url_content_type(u, d)
            ctype_by_plat[plat][ct] += 1
            dom_by_plat[plat][d] += 1

            ym = URL_YEAR_RE.search(u)
            if ym and int(ym.group(1)) <= stale_cutoff_year:
                stale_counter[u] += 1
                if u not in stale_meta:
                    stale_meta[u] = {"Domain": d, "Year": int(ym.group(1)), "Topic": topic, "Platforms": set(), "Own_Present": 0}
                stale_meta[u]["Platforms"].add(plat)
                if own_p:
                    stale_meta[u]["Own_Present"] += 1

    # Build crisp Engine Source DNA table
    dna_rows = []
    for plat in sorted(dom_by_plat.keys()):
        c_tot = sum(ctype_by_plat[plat].values())
        if c_tot == 0:
            continue
        top_ct, top_ct_cnt = ctype_by_plat[plat].most_common(1)[0]
        sec_ct_str = ""
        if len(ctype_by_plat[plat]) > 1:
            sc_n, sc_c = ctype_by_plat[plat].most_common(2)[1]
            sec_ct_str = f"{sc_n} ({sc_c / c_tot * 100:.0f}%)"
        top4 = ", ".join(f"{d} ({c})" for d, c in dom_by_plat[plat].most_common(4))
        dna_rows.append({
            "AI Platform": plat,
            "Total Citations": c_tot,
            "Primary Source Type": f"{top_ct} ({top_ct_cnt / c_tot * 100:.0f}%)",
            "Secondary Source Type": sec_ct_str or "—",
            "Top 4 Domains Driving This Engine": top4,
        })

    ct_df = pd.DataFrame(ctype_by_plat).T.fillna(0)
    if not ct_df.empty:
        ct_pct = ct_df.div(ct_df.sum(axis=1), axis=0).mul(100).round(1).reset_index().rename(columns={"index": "AI Platform"})
    else:
        ct_pct = pd.DataFrame()

    stale_rows = []
    for u, cnt in stale_counter.most_common(30):
        m = stale_meta[u]
        stale_rows.append({
            "Year": m["Year"],
            "Domain": m["Domain"],
            "Times Cited": cnt,
            "AI Platforms": ", ".join(sorted(m["Platforms"])),
            "Topic": m["Topic"],
            "Own Brand In Answer": f"{m['Own_Present']}/{cnt}",
            "URL": u,
        })

    return {
        "engine_dna": pd.DataFrame(dna_rows),
        "content_mix": ct_pct,
        "stale_urls": pd.DataFrame(stale_rows),
    }


def highlight_forensic_html(text: str, brand_config: Dict[str, Any], language: str = "en") -> str:
    """Render clean, magazine-readable HTML (converts **bold**, ### headings, bullets) with subtle brand highlights."""
    if not text:
        return '<div class="answer-reader"><em>(Empty response)</em></div>'

    lexicons = load_json_config("lexicons.json")
    lang_lex = lexicons.get(language, lexicons["en"])
    own_brand = brand_config["own_brand"]
    brand_pats = compile_brand_patterns(brand_config["brands_map"])

    rec_re = re.compile(lang_lex["recommendation"], re.IGNORECASE)
    push_pat = "|".join(x for x in [lang_lex.get("skepticism", ""), lang_lex.get("caveat", "")] if x)
    push_re = re.compile(push_pat, re.IGNORECASE) if push_pat else None

    def _decorate_inline(raw_line: str) -> str:
        s = html.escape(raw_line)
        # Convert Markdown **bold** and *italic* cleanly
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<!\w)\*([^\*\n]+?)\*(?!\w)", r"<em>\1</em>", s)

        # Subtle underlines for recommendation & pushback phrases (avoiding HTML tags)
        def _sub_safe(txt: str, pat: re.Pattern, style: str) -> str:
            parts = re.split(r"(<[^>]+>)", txt)
            for idx in range(0, len(parts), 2):
                parts[idx] = pat.sub(lambda m: f'<span style="{style}">{m.group(0)}</span>', parts[idx])
            return "".join(parts)

        s = _sub_safe(s, rec_re, "border-bottom:2px solid #2563EB;background:#EFF6FF;padding:0 2px;border-radius:3px;")
        if push_re is not None:
            s = _sub_safe(s, push_re, "border-bottom:2px solid #E11D48;background:#FFF1F2;padding:0 2px;border-radius:3px;")

        for bname, bpat in brand_pats.items():
            if bname == own_brand:
                st = "background:#DCFCE7;color:#166534;font-weight:700;padding:1px 6px;border-radius:5px;"
            else:
                st = "background:#FEF3C7;color:#92400E;font-weight:600;padding:1px 6px;border-radius:5px;"
            s = _sub_safe(s, bpat, st)
        return s

    lines = text.splitlines()
    html_blocks: List[str] = []
    in_ul = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_ul:
                html_blocks.append("</ul>")
                in_ul = False
            continue
        # Markdown heading
        m_h = re.match(r"^#{1,4}\s+(.+)$", stripped)
        if m_h:
            if in_ul:
                html_blocks.append("</ul>")
                in_ul = False
            html_blocks.append(f'<div class="ar-h">{_decorate_inline(m_h.group(1))}</div>')
            continue
        # Bullet line
        m_b = re.match(r"^[\*\-•]\s+(.+)$", stripped)
        if m_b:
            if not in_ul:
                html_blocks.append('<ul class="ar-ul">')
                in_ul = True
            html_blocks.append(f'<li>{_decorate_inline(m_b.group(1))}</li>')
            continue
        if in_ul:
            html_blocks.append("</ul>")
            in_ul = False
        html_blocks.append(f'<p class="ar-p">{_decorate_inline(stripped)}</p>')

    if in_ul:
        html_blocks.append("</ul>")

    return f'<div class="answer-reader">{"".join(html_blocks)}</div>'
