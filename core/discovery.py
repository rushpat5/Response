"""Free-flow brand discovery directly from uploaded LLM responses (region-agnostic & fast)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List

import pandas as pd

from core.loader import load_json_config, normalize_text_key

BOLD_LIST_RE = re.compile(
    r"(?m)(?:^\s*(?:[\*\-•]|\d+[\.\)])\s*)(?:\d+[\.\)]\s*)?\*{2}([^*\n:|]{2,36}?)(?::|\*{2}|\s*\()"
)
HEADING_RE = re.compile(
    r"(?m)^#{1,4}\s*(?:\d+[\.\)]\s*)?\*{0,2}([A-ZÀ-ÖØ-ÞŁŚŻŹĆŃĂÂÎȘȚ][^\n:()|]{1,32}?)\*{0,2}\s*$"
)
TABLE_CELL_RE = re.compile(
    r"(?m)^\|\s*\*{0,2}([A-ZÀ-ÖØ-ÞŁŚŻŹĆŃĂÂÎȘȚ][^\n|()]{1,30}?)\*{0,2}\s*\|"
)
NUMBERED_PLAIN_RE = re.compile(
    r"(?m)^\s*\d+[\.\)]\s+([A-ZÀ-ÖØ-ÞŁŚŻŹĆŃĂÂÎȘȚ][A-Za-zÀ-ÖØ-öø-ÿŁłŚśŻżŹźĆćŃńĂăÂâÎîȘșȚț&+\- ]{1,26}?)(?:\s*[:\-–—(]|\s*$)"
)

NOISE_PATTERNS = [
    re.compile(r"^\d+$"),
    re.compile(r"^\d+\s*(?:%|€|£|\$|kg|g|ml|cm|mm|h|hrs|horas|heures|stunden|godzin|ore|mois|meses|months|monate|miesi)", re.I),
    re.compile(r"^(?:size|talla|taille|gr[oö][sß]e|rozmiar|m[aă]rimea?)\s*\d", re.I),
    re.compile(r"^(?:step|etapa|[eé]tape|schritt|krok|pasul?|day|d[ií]a|jour|tag|dzie[nń]|ziua)\s*\d", re.I),
    re.compile(r"^(?:phase|fase|stage|option|opci[oó]n|tip|consejo|conseil|hinweis|wskaz[oó]wka|sfat)", re.I),
    re.compile(r"^(?:https?://|www\.)", re.I),
    re.compile(r"[?!]$"),
]

# Sentence/question prefixes (excludes articles like "Les " when all words are Title-Cased brand names like "Les Petits Culottés")
UNIVERSAL_STOP_PREFIXES = (
    "how ", "what ", "why ", "when ", "where ", "best ", "top ", "for ", "if ",
    "como ", "cómo ", "que ", "qué ", "por ", "para ", "cuando ", "cuándo ", "mejor", "sin ", "con ",
    "comment ", "pourquoi ", "quand ", "meilleur", "sans ", "avec ", "pour ",
    "wie ", "was ", "warum ", "wann ", "beste", "ohne ", "mit ", "für ",
    "jak ", "co ", "dlaczego ", "kiedy ", "najlepsz", "dla ", "bez ", "czy ",
    "cum ", "ce ", "de ce ", "când ", "cel mai ", "cea mai ", "pentru ", "fără ",
)

ARTICLE_PREFIXES = ("the ", "a ", "an ", "los ", "las ", "el ", "la ", "un ", "una ", "les ", "des ", "une ", "die ", "der ", "das ", "ein ", "eine ")


def _clean_candidate(raw: str) -> str:
    s = raw.strip(' :-–—•*._,;/\t"\'“”«»()')
    s = re.sub(r"^\d+[\.\)\-]\s*", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _is_noise(candidate: str, stop_set: set) -> bool:
    if not candidate or len(candidate) < 2 or len(candidate) > 30:
        return True
    words = candidate.split()
    if len(words) > 4:
        return True
    norm = normalize_text_key(candidate)
    if norm in stop_set or len(norm) < 2:
        return True
    if any(norm.startswith(p) for p in UNIVERSAL_STOP_PREFIXES):
        return True
    # Allow article-prefixed proper brand names like "Les Petits Culottés" only if >=2 subsequent words are Capitalized
    if any(norm.startswith(a) for a in ARTICLE_PREFIXES):
        cap_words = sum(1 for w in words[1:] if w and w[0].isupper())
        if cap_words < max(1, len(words) - 1):
            return True
    if any(pat.search(candidate) for pat in NOISE_PATTERNS):
        return True
    if candidate == candidate.lower() and not any(ch.isdigit() for ch in candidate):
        return True
    # Reject 2-3 word generic headings where 2nd word is lowercase (e.g., "Fuentes consultadas", "Piel sensible")
    if len(words) >= 2 and words[1][0].islower() and words[1].lower() not in ("by", "of", "and", "&", "de", "y", "et", "und", "i", "di"):
        return True
    return False


def discover_brands_freeflow(
    df: pd.DataFrame,
    primary_brand: str,
    primary_aliases: List[str],
    sister_brands: List[str],
    language: str = "en",
    max_candidates: int = 30,
    min_hits: int = 3,
) -> pd.DataFrame:
    """
    Fast, language-agnostic free-flow brand discovery directly from uploaded LLM responses.
    Uses structural extraction + capitalization-consistency filtering to strip generic nouns
    across UK, ES, FR, DE, PL, and RO without hardcoded competitor lists.
    """
    lexicons = load_json_config("lexicons.json")
    stop_list = list(lexicons.get("en", {}).get("non_brand_headings", []))
    if language in lexicons:
        stop_list += lexicons[language].get("non_brand_headings", [])
    stop_set = {normalize_text_key(x) for x in stop_list}

    valid_bodies = df.loc[~df["is_error_or_empty"], "clean_body"].dropna().astype(str)
    if valid_bodies.empty:
        return pd.DataFrame(columns=["Include", "Brand", "Role", "Aliases (| separated)", "Structural Hits", "Total Row Mentions"])

    # Pass 1: Structural scan across valid bodies (sample cap 6000 rows for instant speed on huge files)
    scan_bodies = valid_bodies.iloc[-6000:] if len(valid_bodies) > 6000 else valid_bodies
    scale_factor = len(valid_bodies) / len(scan_bodies)

    norm_counts: Counter = Counter()
    surface_counts: Dict[str, Counter] = defaultdict(Counter)

    for body in scan_bodies:
        row_seen = set()
        for pat in (BOLD_LIST_RE, HEADING_RE, TABLE_CELL_RE, NUMBERED_PLAIN_RE):
            for match in pat.findall(body):
                cand = _clean_candidate(match)
                if _is_noise(cand, stop_set):
                    continue
                norm = normalize_text_key(cand)
                if norm not in row_seen:
                    norm_counts[norm] += 1
                    row_seen.add(norm)
                surface_counts[norm][cand] += 1

    # Pick canonical casing per normalized entity (prefer Title Case over ALL CAPS)
    canonical_name: Dict[str, str] = {}
    for norm, sc in surface_counts.items():
        top_forms = sc.most_common(5)
        best = top_forms[0][0]
        if best.isupper() and len(top_forms) > 1:
            for alt, cnt in top_forms[1:]:
                if not alt.isupper() and cnt >= top_forms[0][1] * 0.2:
                    best = alt
                    break
        elif best.isupper() and len(best) > 4:
            best = best.title()
        canonical_name[norm] = best

    primary_norm = normalize_text_key(primary_brand)
    sister_norms = {normalize_text_key(s): s for s in sister_brands if s}

    root_norms = set(n for n, c in norm_counts.items() if c >= min_hits and len(n.split()) == 1)
    root_norms.add(primary_norm)
    root_norms.update(sister_norms.keys())

    merged_counts: Counter = Counter()
    merged_aliases: Dict[str, set] = defaultdict(set)

    for norm, cnt in norm_counts.items():
        if cnt < min_hits:
            continue
        tokens = norm.split()
        if len(tokens) >= 2 and tokens[0] in root_norms and len(tokens[0]) >= 4:
            parent = tokens[0]
            merged_counts[parent] += cnt
            merged_aliases[parent].add(canonical_name.get(parent, parent.title()))
        else:
            merged_counts[norm] += cnt
            for form, _ in surface_counts[norm].most_common(4):
                merged_aliases[norm].add(form)

    # Pass 2: Capitalization-consistency filter & fast single-pass counting on sample_blob
    # Real brands appear Capitalized in prose (>50% of occurrences); generic nouns appear lowercase!
    used_norms = {primary_norm} | set(sister_norms.keys())
    raw_ranked = [
        (norm, cnt)
        for norm, cnt in merged_counts.most_common(max_candidates * 3)
        if norm not in used_norms
    ]

    sample_text_for_cap = "\n".join(scan_bodies.iloc[:1500].tolist())
    filtered_candidates = []
    for norm, struct_cnt in raw_ranked:
        canon = canonical_name.get(norm, norm.title())
        # Check capitalization ratio for single-word candidates (multi-word proper names rarely false-positive)
        if len(canon.split()) == 1 and len(sample_text_for_cap) > 200:
            all_hits = len(re.findall(r"(?<!\w)" + re.escape(canon) + r"(?!\w)", sample_text_for_cap, re.IGNORECASE))
            cap_hits = len(re.findall(r"(?<!\w)" + re.escape(canon[0].upper()) + re.escape(canon[1:]) + r"(?!\w)", sample_text_for_cap))
            upper_hits = len(re.findall(r"(?<!\w)" + re.escape(canon.upper()) + r"(?!\w)", sample_text_for_cap))
            if all_hits >= 5 and (cap_hits + upper_hits) / all_hits < 0.45:
                continue
        filtered_candidates.append((norm, struct_cnt, canon))
        if len(filtered_candidates) >= max_candidates:
            break

    # Build fast single-pass lookup across scan_bodies to estimate total row mentions cleanly
    entity_aliases: Dict[str, List[str]] = {}
    entity_meta: Dict[str, Dict[str, Any]] = {}

    prim_aliases_clean = sorted(set([primary_brand] + list(primary_aliases)))
    entity_aliases[primary_brand] = prim_aliases_clean
    entity_meta[primary_brand] = {"Role": "Own Brand", "Structural Hits": int(round(merged_counts.get(primary_norm, 0) * scale_factor))}

    for s_norm, s_name in sister_norms.items():
        entity_aliases[s_name] = [s_name]
        entity_meta[s_name] = {"Role": "Sister / Global Brand", "Structural Hits": int(round(merged_counts.get(s_norm, 0) * scale_factor))}

    for norm, struct_cnt, canon in filtered_candidates:
        aliases = sorted(set([canon] + list(merged_aliases.get(norm, set()))))
        seen_low = set()
        uniq_aliases = []
        for a in aliases:
            al = a.lower()
            if al not in seen_low:
                seen_low.add(al)
                uniq_aliases.append(a)
        entity_aliases[canon] = uniq_aliases[:4]
        entity_meta[canon] = {"Role": "Competitor", "Structural Hits": int(round(struct_cnt * scale_factor))}

    # Single combined regex pass over scan_bodies (10x faster than 35 separate str.contains scans)
    alias_to_brand: Dict[str, str] = {}
    all_escaped: List[str] = []
    for bname, als in entity_aliases.items():
        for a in als:
            key = normalize_text_key(a)
            if key and key not in alias_to_brand:
                alias_to_brand[key] = bname
                all_escaped.append(re.escape(a))
                if key != a.lower():
                    all_escaped.append(re.escape(key))

    all_escaped = sorted(set(all_escaped), key=len, reverse=True)
    combined_re = re.compile(r"(?<!\w)(?:" + "|".join(all_escaped) + r")(?!\w)", re.IGNORECASE) if all_escaped else None

    row_hits_counter: Counter = Counter()
    if combined_re is not None:
        for body in scan_bodies:
            seen_b = set()
            for m in combined_re.findall(body):
                bn = alias_to_brand.get(normalize_text_key(m))
                if bn:
                    seen_b.add(bn)
            for bn in seen_b:
                row_hits_counter[bn] += 1

    rows: List[Dict[str, Any]] = []
    comp_rank = 0
    # Order Own Brand -> Sister -> Competitors by estimated row mentions
    ordered_names = [primary_brand] + list(sister_norms.values()) + [
        c for _, _, c in sorted(filtered_candidates, key=lambda x: -row_hits_counter.get(x[2], 0))
    ]

    for bname in ordered_names:
        role = entity_meta[bname]["Role"]
        est_hits = int(round(row_hits_counter.get(bname, 0) * scale_factor))
        if role == "Sister / Global Brand" and est_hits == 0:
            continue
        if role == "Competitor" and est_hits < min_hits:
            continue
        include_flag = True if role != "Competitor" else (comp_rank < 15)
        if role == "Competitor":
            comp_rank += 1
        rows.append({
            "Include": include_flag,
            "Brand": bname,
            "Role": role,
            "Aliases (| separated)": " | ".join(entity_aliases[bname]),
            "Structural Hits": entity_meta[bname]["Structural Hits"],
            "Total Row Mentions": est_hits,
        })

    return pd.DataFrame(rows)


def parse_brand_table_to_config(brand_df: pd.DataFrame, merge_sister_into_own: bool = False) -> Dict[str, Any]:
    """Convert verified Streamlit data_editor brand table into compiled lookup structure."""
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
