"""High-accuracy hybrid brand discovery: catches all real market brands + novel brands with zero heading noise."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import pandas as pd

from core.loader import load_json_config, normalize_text_key

BOLD_LIST_RE = re.compile(
    r"(?m)(?:^\s*(?:[\*\-•]|\d+[\.\)])\s*)(?:\d+[\.\)]\s*)?\*{2}([^*\n:|]{2,34}?)(?::|\*{2}|\s*\()"
)
HEADING_RE = re.compile(
    r"(?m)^#{1,4}\s*(?:\d+[\.\)]\s*)?\*{0,2}([A-ZÀ-ÖØ-ÞŁŚŻŹĆŃĂÂÎȘȚ][^\n:()|]{1,30}?)\*{0,2}\s*$"
)
TABLE_CELL_RE = re.compile(
    r"(?m)^\|\s*\*{0,2}([A-ZÀ-ÖØ-ÞŁŚŻŹĆŃĂÂÎȘȚ][^\n|()]{1,28}?)\*{0,2}\s*\|"
)

# TOKEN-LEVEL BAN: If ANY word inside a discovered candidate is in this set, it is NEVER a baby-care brand!
# Completely prevents "Source", "Sources Used", "Key Takeaway", "Safety Tip", "Price Comparison", etc.
BANNED_TOKENS = {
    # Meta / Citation / Structure words (all 6 languages)
    "source", "sources", "reference", "references", "citation", "citations", "used", "cited",
    "fuente", "fuentes", "consultadas", "referencia", "referencias", "quelle", "quellen",
    "zrodlo", "zrodla", "sursa", "surse", "link", "links", "url", "urls", "website", "websites",
    "summary", "verdict", "conclusion", "takeaway", "takeaways", "overview", "recap", "resumen",
    "fazit", "podsumowanie", "rezumat", "concluzie", "key", "bottom", "line", "final", "quick",
    "answer", "answers", "response", "question", "questions", "note", "notes", "important",
    "tip", "tips", "advice", "guide", "step", "steps", "option", "options", "choice", "choices",
    "pros", "cons", "pro", "con", "advantage", "advantages", "disadvantage", "disadvantages",
    "benefit", "benefits", "feature", "features", "drawback", "drawbacks", "detail", "details",
    "comparison", "compare", "comparativa", "vergleich", "porownanie", "comparatie",
    "recommendation", "recommendations", "recommended", "best", "top", "worst", "winner",
    "alternative", "alternatives", "review", "reviews", "rating", "ratings", "score", "test", "tests",
    "study", "studies", "research", "evidence", "proof", "result", "results", "data", "fact", "facts",
    # Category / Generic Parenting words
    "nappy", "nappies", "diaper", "diapers", "panal", "panales", "couche", "couches", "windel", "windeln",
    "pielucha", "pieluchy", "pieluszki", "scutec", "scutece", "wipe", "wipes", "toallitas", "lingettes",
    "pant", "pants", "pull", "pullup", "pullups", "cloth", "disposable", "reusable", "swim",
    "brand", "brands", "marca", "marcas", "marque", "marques", "marke", "marken", "marka", "marki",
    "product", "products", "range", "model", "type", "types", "size", "sizes", "talla", "taille", "grosse",
    "baby", "babies", "newborn", "newborns", "toddler", "toddlers", "child", "children", "infant", "parent", "parents",
    "bebe", "bebes", "padres", "eltern", "dziecko", "rodzice", "bebelus", "parinti",
    "skin", "rash", "sensitive", "hypoallergenic", "safety", "safe", "toxic", "nontoxic", "chemical", "chemicals",
    "ingredient", "ingredients", "material", "materials", "fragrance", "perfume", "lotion", "chlorine",
    "absorption", "absorbency", "leak", "leaks", "leakage", "dryness", "comfort", "softness", "fit", "breathability",
    "sleep", "overnight", "night", "nighttime", "daytime", "routine", "care", "hygiene", "change", "changing",
    "price", "cost", "budget", "value", "affordable", "expensive", "premium", "cheap", "deal", "deals", "bargain",
    "sustainability", "sustainable", "eco", "organic", "natural", "biodegradable", "certification", "certifications",
    "check", "warning", "caution", "myth", "truth", "why", "how", "what", "when", "where", "which", "who",
    # Publishers, NGOs, Institutions, Certifications, Retailers-as-guides
    "nhs", "aap", "aep", "who", "oms", "cdc", "nice", "unicef", "ocu", "anses", "uokik", "imid", "fda",
    "ministry", "ministerio", "academy", "association", "society", "institute", "hospital", "clinic", "university",
    "pediatrician", "pediatricians", "midwife", "midwives", "doctor", "doctors", "dermatologist",
    "oeko", "tex", "oekotex", "standard", "fsc", "tcf", "ecf", "sap", "dermatest", "ecolabel", "blauer", "engel",
    "nordic", "swan", "stiftung", "warentest", "okotest", "millions", "choisir",
    "mumsnet", "netmums", "madeformums", "babycenter", "healthychildren", "mayo", "bumdeal", "whattoexpect",
    "amazon", "google", "youtube", "instagram", "facebook", "tiktok", "reddit", "wikipedia", "trustpilot",
    "good", "housekeeping", "consumer", "reports", "pais", "mundo", "hola", "abc", "familia",
    "description", "descripcion", "location", "availability", "verdict", "example", "examples", "general",
    "supermarket", "own", "store", "online", "bulk", "pack", "packs", "starter", "trap", "sizing",
}

NOISE_PATTERNS = [
    re.compile(r"^\d+$"),
    re.compile(r"^\d+\s*(?:%|€|£|\$|kg|g|ml|cm|mm|h|hrs|horas|heures|stunden|godzin|ore)", re.I),
    re.compile(r"^(?:https?://|www\.)", re.I),
    re.compile(r"[?!]$"),
]


def _clean_candidate(raw: str) -> str:
    s = raw.strip(' :-–—•*._,;/\t"\'“”«»()')
    s = re.sub(r"^\d+[\.\)\-]\s*", "", s).strip()
    return re.sub(r"\s+", " ", s)


def _has_banned_token(candidate: str) -> bool:
    norm = normalize_text_key(candidate)
    # Split on whitespace and punctuation
    tokens = [t for t in re.split(r"[^a-z0-9]+", norm) if t]
    if not tokens:
        return True
    # Allow "eco" ONLY in "Eco by Naty" (handled via known pool); otherwise ban generic tokens
    return any(t in BANNED_TOKENS for t in tokens)


def discover_brands_hybrid(
    df: pd.DataFrame,
    primary_brand: str,
    primary_aliases: List[str],
    sister_brands: List[str],
    language: str = "en",
    known_brand_groups: Optional[List[List[str]]] = None,
    known_category_brands: Optional[List[str]] = None,
    max_novel: int = 8,
    min_hits: int = 3,
) -> pd.DataFrame:
    """
    Two-tier high-accuracy brand discovery:
      Tier 1 (Verified Market Brands): Scans your uploaded responses for all real category brands
              & retail groups that ACTUALLY appear in this file (catches plain-text platforms too!).
      Tier 2 (Emerging / Novel Brands): Structurally discovers any NEW brand not in the pool,
              strictly gated by token-level noise bans (so 'Source' / 'Sources Used' can NEVER appear).
    """
    valid_bodies = df.loc[~df["is_error_or_empty"], "clean_body"].dropna().astype(str)
    if valid_bodies.empty:
        return pd.DataFrame(columns=["Include", "Brand", "Role", "Aliases (| separated)", "Answers Found In"])

    scan_bodies = valid_bodies.iloc[-8000:] if len(valid_bodies) > 8000 else valid_bodies
    scale = len(valid_bodies) / len(scan_bodies)

    primary_norm = normalize_text_key(primary_brand)
    sister_norms = {normalize_text_key(s): s for s in sister_brands if s}

    # Build Tier 1 entity dictionary (Own Brand + Sister + Retail Groups + Known Category Brands)
    entity_aliases: Dict[str, List[str]] = {}
    entity_role: Dict[str, str] = {}
    covered_norms = set()

    # Own brand
    p_als = list(dict.fromkeys([primary_brand] + list(primary_aliases)))
    entity_aliases[primary_brand] = p_als
    entity_role[primary_brand] = "Own Brand"
    for a in p_als:
        covered_norms.add(normalize_text_key(a))

    # Sister brand(s)
    for sn, sname in sister_norms.items():
        if sn not in covered_norms:
            entity_aliases[sname] = [sname]
            entity_role[sname] = "Sister / Global Brand"
            covered_norms.add(sn)

    # Known retail brand groups (e.g. ["Aldi Mamia", "Mamia", "Aldi"])
    for grp in (known_brand_groups or []):
        if not grp:
            continue
        display = grp[0]
        als = list(dict.fromkeys(grp))
        if normalize_text_key(display) in covered_norms:
            continue
        entity_aliases[display] = als
        entity_role[display] = "Competitor"
        for a in als:
            covered_norms.add(normalize_text_key(a))

    # Known European category brands
    for kb in (known_category_brands or []):
        nk = normalize_text_key(kb)
        if not nk or nk in covered_norms:
            continue
        entity_aliases[kb] = [kb]
        entity_role[kb] = "Competitor"
        covered_norms.add(nk)

    # Single combined regex pass for ALL Tier 1 brands across scan_bodies (ultra fast!)
    alias_to_brand: Dict[str, str] = {}
    all_esc: List[str] = []
    for bname, als in entity_aliases.items():
        for a in als:
            k = normalize_text_key(a)
            if k and k not in alias_to_brand:
                alias_to_brand[k] = bname
                all_esc.append(re.escape(a))
                if k != a.lower():
                    all_esc.append(re.escape(k))

    all_esc = sorted(set(all_esc), key=len, reverse=True)
    comb_re = re.compile(r"(?<!\w)(?:" + "|".join(all_esc) + r")(?!\w)", re.IGNORECASE)

    tier1_hits: Counter = Counter()
    for body in scan_bodies:
        seen = set()
        for m in comb_re.findall(body):
            bn = alias_to_brand.get(normalize_text_key(m))
            if bn:
                seen.add(bn)
        for bn in seen:
            tier1_hits[bn] += 1

    # Tier 2: Discover any EMERGING/NOVEL brand not already covered by Tier 1
    novel_counts: Counter = Counter()
    novel_surfaces: Dict[str, Counter] = defaultdict(Counter)
    for body in scan_bodies:
        row_seen = set()
        for pat in (BOLD_LIST_RE, HEADING_RE, TABLE_CELL_RE):
            for match in pat.findall(body):
                cand = _clean_candidate(match)
                if not cand or len(cand) < 3 or len(cand) > 24:
                    continue
                words = cand.split()
                if len(words) > 2:
                    continue
                if any(np.search(cand) for np in NOISE_PATTERNS):
                    continue
                if cand == cand.lower():
                    continue
                if len(words) == 2 and words[1][0].islower() and words[1].lower() not in ("&", "+"):
                    continue
                nk = normalize_text_key(cand)
                if nk in covered_norms or any(t in covered_norms for t in nk.split()):
                    continue
                if _has_banned_token(cand):
                    continue
                if nk not in row_seen:
                    novel_counts[nk] += 1
                    row_seen.add(nk)
                novel_surfaces[nk][cand] += 1

    # Strict capitalization consistency check on novel candidates
    sample_blob = "\n".join(scan_bodies.iloc[:1500].tolist())
    novel_rows = []
    for nk, cnt in novel_counts.most_common(max_novel * 3):
        if cnt < max(min_hits, 4):
            continue
        canon = novel_surfaces[nk].most_common(1)[0][0]
        if canon.isupper() and len(canon) > 4:
            canon = canon.title()
        if len(canon.split()) == 1 and len(sample_blob) > 200:
            all_h = len(re.findall(r"(?<!\w)" + re.escape(canon) + r"(?!\w)", sample_blob, re.I))
            cap_h = len(re.findall(r"(?<!\w)(?:" + re.escape(canon[0].upper() + canon[1:]) + "|" + re.escape(canon.upper()) + r")(?!\w)", sample_blob))
            if all_h >= 4 and cap_h / all_h < 0.70:
                continue
        est = int(round(cnt * scale))
        novel_rows.append({
            "Include": False,  # Unchecked by default so novel entities NEVER accidentally poison data; user can 1-click tick!
            "Brand": canon,
            "Role": "Competitor",
            "Aliases (| separated)": canon,
            "Answers Found In": est,
        })
        if len(novel_rows) >= max_novel:
            break

    # Assemble clean verified brand table
    rows: List[Dict[str, Any]] = []
    # Own Brand always first
    rows.append({
        "Include": True,
        "Brand": primary_brand,
        "Role": "Own Brand",
        "Aliases (| separated)": " | ".join(entity_aliases[primary_brand]),
        "Answers Found In": int(round(tier1_hits[primary_brand] * scale)),
    })

    # Sister Brand(s) if present
    for sname in sister_norms.values():
        est = int(round(tier1_hits[sname] * scale))
        if est > 0:
            rows.append({
                "Include": True,
                "Brand": sname,
                "Role": "Sister / Global Brand",
                "Aliases (| separated)": sname,
                "Answers Found In": est,
            })

    # Tier 1 Verified Competitors actually present in uploaded file, ranked by volume
    comp_candidates = [
        (bn, int(round(tier1_hits[bn] * scale)))
        for bn, rl in entity_role.items()
        if rl == "Competitor" and int(round(tier1_hits[bn] * scale)) >= min_hits
    ]
    comp_candidates.sort(key=lambda x: -x[1])

    for idx, (bn, est) in enumerate(comp_candidates):
        rows.append({
            "Include": idx < 18,  # Auto-track up to top 18 verified real competitors found in file
            "Brand": bn,
            "Role": "Competitor",
            "Aliases (| separated)": " | ".join(entity_aliases[bn]),
            "Answers Found In": est,
        })

    rows.extend(novel_rows)
    return pd.DataFrame(rows)


def parse_brand_table_to_config(brand_df: pd.DataFrame, merge_sister_into_own: bool = False) -> Dict[str, Any]:
    active = brand_df[brand_df["Include"] == True].copy()
    own_brand = None
    sister_brands: List[str] = []
    brands_map: Dict[str, List[str]] = {}
    role_map: Dict[str, str] = {}

    for _, r in active.iterrows():
        bname = str(r["Brand"]).strip()
        if not bname:
            continue
        role = str(r.get("Role", "Competitor")).strip()
        raw_aliases = str(r.get("Aliases (| separated)", bname))
        aliases = [a.strip() for a in raw_aliases.split("|") if a.strip()]
        if bname not in aliases:
            aliases.insert(0, bname)

        if role == "Own Brand":
            own_brand = bname
            brands_map[bname] = list(dict.fromkeys(aliases))
            role_map[bname] = "Own Brand"
        elif role == "Sister / Global Brand":
            sister_brands.append(bname)
            if merge_sister_into_own and own_brand:
                brands_map[own_brand] = list(dict.fromkeys(brands_map[own_brand] + aliases))
            else:
                brands_map[bname] = list(dict.fromkeys(aliases))
                role_map[bname] = "Sister / Global Brand"
        else:
            brands_map[bname] = list(dict.fromkeys(aliases))
            role_map[bname] = "Competitor"

    if own_brand is None and brands_map:
        own_brand = next(iter(brands_map.keys()))
        role_map[own_brand] = "Own Brand"

    return {
        "own_brand": own_brand or "Pampers",
        "sister_brands": sister_brands,
        "merge_sister_into_own": merge_sister_into_own,
        "brands_map": brands_map,
        "role_map": role_map,
    }
