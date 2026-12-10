"""File ingestion, flexible schema mapping, citation-safe text cleaning, and row hygiene."""
from __future__ import annotations

import io
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REF_SPLIT_RE = re.compile(r"-{4,}\s*References\s*-{4,}", re.IGNORECASE)
# Catch trailing "**Sources:**", "**Sources Used:**", "### Sources", "**Fuentes consultadas:**", "Quellen:", etc.
TRAILING_SOURCES_RE = re.compile(
    r"(?im)^\s*(?:#{1,4}\s*)?\*{0,2}(?:sources?(?:\s+used|\s+cited)?|references?|fuentes?(?:\s+consultadas)?|quellen(?:angaben)?|[zź]r[oó]d[lł]a|surse(?:\s+utilizate)?)\s*:?\*{0,2}\s*:?\s*$",
)
# Inline citation links whose anchor text is a domain (e.g. ([dodot.es](https://...)) or [www.ocu.org](https://...))
MD_DOMAIN_LINK_RE = re.compile(
    r"\(?\[\s*(?:https?://)?(?:www\.)?[a-z0-9\-]+(?:\.[a-z0-9\-]+)+(?:/[^\]]*)?\s*\]\(https?://[^\)]+\)\)?",
    re.IGNORECASE,
)
MD_PROSE_LINK_RE = re.compile(r"\[([^\]]+)\]\(https?://[^\)]+\)")
BARE_URL_RE = re.compile(r"https?://[^\s\)\]>\"\'`]+")
PAREN_DOMAIN_RE = re.compile(r"\(\s*(?:www\.)?[a-z0-9\-]+(?:\.[a-z0-9\-]+)+\s*\)", re.IGNORECASE)
# Empty dangling bullets left behind after stripping links, e.g. "- ", "* ", "1. "
EMPTY_BULLET_LINE_RE = re.compile(r"(?m)^\s*(?:[\*\-•]|\d+[\.\)])\s*$")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
WS_RE = re.compile(r"[ \t]+")

SCHEMA_HINTS: Dict[str, List[str]] = {
    "Date": ["date", "run date", "run_date", "collection date", "timestamp"],
    "Country": ["country", "market", "region", "locale"],
    "Topic": ["topic", "category", "theme", "pillar"],
    "Sub-topic": ["sub-topic", "subtopic", "sub_topic", "sub category"],
    "Search Intent": ["search intent", "intent", "search_intent"],
    "Branded / Non-Branded": [
        "branded / non-branded", "branded/non-branded", "branded",
        "brand type", "prompt type", "branded_status",
    ],
    "Model": ["model", "llm model", "engine version", "model version"],
    "AI Platform": ["ai platform", "platform", "engine", "llm", "provider"],
    "Prompt": ["prompt", "question", "query", "prompt text"],
    "LLM Response": ["llm response", "response", "answer", "ai response", "raw response", "output"],
    "Prompt (English)": ["prompt (english)", "english prompt", "prompt_en", "prompt english"],
    "Prompt ID": ["prompt id", "prompt_id", "id", "query id"],
    "Citations": ["citations", "sources", "cited urls", "references", "links"],
}


def load_json_config(filename: str) -> Dict[str, Any]:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base_dir, "config", filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text_key(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("®", "").replace("™", "").replace("©", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def read_uploaded_files(uploaded_files: List[Any]) -> Tuple[pd.DataFrame, List[str]]:
    frames: List[pd.DataFrame] = []
    source_names: List[str] = []
    for fobj in uploaded_files:
        if isinstance(fobj, str):
            fname = os.path.basename(fobj)
            ext = os.path.splitext(fname)[1].lower()
            if ext in (".xlsx", ".xls"):
                xls = pd.ExcelFile(fobj)
                df_part = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
            else:
                df_part = pd.read_csv(fobj)
        else:
            fname = getattr(fobj, "name", "uploaded_file")
            ext = os.path.splitext(fname)[1].lower()
            raw_bytes = fobj.getvalue() if hasattr(fobj, "getvalue") else fobj.read()
            bio = io.BytesIO(raw_bytes)
            if ext in (".xlsx", ".xls"):
                xls = pd.ExcelFile(bio)
                df_part = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
            else:
                df_part = pd.read_csv(bio)
        df_part["_source_file"] = fname
        frames.append(df_part)
        source_names.append(fname)
    if not frames:
        return pd.DataFrame(), []
    return pd.concat(frames, ignore_index=True), source_names


def guess_column_mapping(columns: List[str]) -> Dict[str, Optional[str]]:
    col_lower_map = {str(c).strip().lower(): c for c in columns}
    mapping: Dict[str, Optional[str]] = {}
    for canonical, hints in SCHEMA_HINTS.items():
        found = next((col_lower_map[h] for h in hints if h in col_lower_map), None)
        if found is None:
            for c_low, c_orig in col_lower_map.items():
                if any(h in c_low for h in hints):
                    if (canonical == "Prompt" and "english" in c_low) or (canonical == "Topic" and "sub" in c_low):
                        continue
                    found = c_orig
                    break
        mapping[canonical] = found
    return mapping


def detect_region_code(df: pd.DataFrame, country_col: Optional[str]) -> str:
    if not country_col or country_col not in df.columns:
        return "UK"
    vals = df[country_col].dropna().astype(str).str.strip().str.upper()
    if vals.empty:
        return "UK"
    top = vals.value_counts().index[0]
    alias_map = {
        "GB": "UK", "UNITED KINGDOM": "UK", "UK": "UK",
        "ES": "ES", "SPAIN": "ES", "ESPAÑA": "ES",
        "FR": "FR", "FRANCE": "FR",
        "DE": "DE", "GERMANY": "DE", "DEUTSCHLAND": "DE",
        "PL": "PL", "POLAND": "PL", "POLSKA": "PL",
        "RO": "RO", "ROMANIA": "RO", "ROMÂNIA": "RO",
    }
    return alias_map.get(top, "OTHER")


def split_body_and_references(raw_text: str) -> Tuple[str, str]:
    """
    Split raw LLM response into clean readable prose and references footer.
    Strips both '---References---' AND trailing '**Sources:**' / '**Sources Used:**' blocks,
    inline domain links, and dangling empty bullets so answers read cleanly and never trigger
    false brand mentions.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return "", ""

    parts = REF_SPLIT_RE.split(raw_text, maxsplit=1)
    body = parts[0]
    refs = parts[1] if len(parts) > 1 else ""

    # Strip trailing "**Sources:**" / "**Sources Used:**" / "### Sources" block if located in second half of answer
    m_src = None
    for m in TRAILING_SOURCES_RE.finditer(body):
        if m.start() >= len(body) * 0.35:
            m_src = m
            break
    if m_src is not None:
        refs = (body[m_src.start():] + "\n" + refs).strip()
        body = body[:m_src.start()]

    # Remove inline domain citations entirely: ([dodot.es](https://...)) -> ""
    body_clean = MD_DOMAIN_LINK_RE.sub("", body)
    # Keep prose anchor text for descriptive links: [Mustela](https://...) -> Mustela
    body_clean = MD_PROSE_LINK_RE.sub(r"\1", body_clean)
    # Strip any bare URLs & parenthesized domain citations
    body_clean = BARE_URL_RE.sub("", body_clean)
    body_clean = PAREN_DOMAIN_RE.sub("", body_clean)
    # Clean up empty parentheses, empty dangling bullet lines, and extra whitespace
    body_clean = re.sub(r"\(\s*[,;]?\s*\)", "", body_clean)
    body_clean = EMPTY_BULLET_LINE_RE.sub("", body_clean)
    body_clean = re.sub(r"\s+([\.,;:])", r"\1", body_clean)
    body_clean = WS_RE.sub(" ", body_clean)
    body_clean = MULTI_BLANK_RE.sub("\n\n", body_clean).strip()
    return body_clean, refs.strip()


def prepare_dataset(
    raw_df: pd.DataFrame,
    col_map: Dict[str, Optional[str]],
    language: str = "en",
) -> pd.DataFrame:
    lexicons = load_json_config("lexicons.json")
    lang_lex = lexicons.get(language, lexicons["en"])
    error_phrases = list(set(lang_lex.get("error_phrases", []) + lexicons["en"].get("error_phrases", [])))

    df = pd.DataFrame(index=raw_df.index)
    df["_row_id"] = range(1, len(raw_df) + 1)
    df["_source_file"] = raw_df["_source_file"].astype(str) if "_source_file" in raw_df.columns else "upload"

    def _get(canon: str, default: Any = "") -> pd.Series:
        src = col_map.get(canon)
        return raw_df[src] if src and src in raw_df.columns else pd.Series([default] * len(raw_df), index=raw_df.index)

    date_raw = _get("Date", "")
    parsed_dates = pd.to_datetime(date_raw, errors="coerce")
    df["Date"] = parsed_dates
    df["Date_str"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna(date_raw.astype(str).str.strip())
    df.loc[df["Date_str"].isin(["", "NaT", "nan", "None"]), "Date_str"] = "Single Run"

    df["Country"] = _get("Country", "Unknown").fillna("Unknown").astype(str).str.strip().str.upper()
    df["Topic"] = _get("Topic", "Unspecified").fillna("Unspecified").astype(str).str.strip()
    df["Sub-topic"] = _get("Sub-topic", "Unspecified").fillna("Unspecified").astype(str).str.strip()
    df["Search Intent"] = _get("Search Intent", "Unspecified").fillna("Unspecified").astype(str).str.strip()
    df["Branded / Non-Branded"] = _get("Branded / Non-Branded", "Unspecified").fillna("Unspecified").astype(str).apply(_normalize_bnb)
    df["AI Platform"] = _get("AI Platform", "Unknown Platform").fillna("Unknown Platform").astype(str).str.strip()
    df["Model"] = _get("Model", "Unknown Model").fillna("Unknown Model").astype(str).str.strip()
    df["Prompt"] = _get("Prompt", "").fillna("").astype(str).str.strip()
    df["Prompt (English)"] = _get("Prompt (English)", "").fillna("").astype(str).str.strip()
    df.loc[df["Prompt (English)"] == "", "Prompt (English)"] = df.loc[df["Prompt (English)"] == "", "Prompt"]

    pid_src = col_map.get("Prompt ID")
    if pid_src and pid_src in raw_df.columns:
        df["Prompt_Key"] = raw_df[pid_src].fillna("").astype(str).str.strip()
        empty_k = df["Prompt_Key"] == ""
        df.loc[empty_k, "Prompt_Key"] = df.loc[empty_k, "Prompt"].apply(normalize_text_key)
    else:
        df["Prompt_Key"] = df["Prompt"].apply(normalize_text_key)

    df["LLM Response"] = _get("LLM Response", "").fillna("").astype(str)
    df["Extra_Citations"] = _get("Citations", "").fillna("").astype(str)

    bodies, refs = [], []
    for txt in df["LLM Response"]:
        b, r = split_body_and_references(txt)
        bodies.append(b)
        refs.append(r)
    df["clean_body"] = bodies
    df["raw_references"] = refs

    err_patterns = [re.escape(p.lower()) for p in error_phrases if p]
    err_re = re.compile("|".join(err_patterns), re.IGNORECASE) if err_patterns else None

    resp_stripped = df["LLM Response"].str.strip()
    body_stripped = df["clean_body"].str.strip()
    is_empty = (resp_stripped == "") | (resp_stripped.str.lower().isin(["nan", "none", "null", "no response", "n/a", "#n/a"]))
    is_body_empty = body_stripped.str.len() < 10
    is_err_msg = (body_stripped.str.len() < 280) & (body_stripped.str.contains(err_re, na=False) if err_re is not None else False)

    df["is_error_or_empty"] = is_empty | is_body_empty | is_err_msg
    df["error_reason"] = ""
    df.loc[is_empty, "error_reason"] = "No Response / Empty"
    df.loc[~is_empty & is_body_empty, "error_reason"] = "Blank Body (References Only)"
    df.loc[~is_empty & ~is_body_empty & is_err_msg, "error_reason"] = "Platform Technical Error"
    df["is_duplicate"] = df.duplicated(subset=["Date_str", "AI Platform", "Prompt_Key"], keep="first")

    return df


def _normalize_bnb(val: str) -> str:
    low = val.lower().strip()
    if "non" in low or "unbranded" in low or "generic" in low:
        return "Non-Branded"
    if "brand" in low:
        return "Branded"
    return val.strip() if val and val.strip() else "Unspecified"
