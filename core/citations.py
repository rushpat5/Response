"""Citation extraction, punycode decoding, B.com vs Sister vs Competitor vs 3PP classification."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

import pandas as pd

from core.loader import normalize_text_key

URL_RE = re.compile(r"https?://[^\s\)\]>\"\'`]+")


def _decode_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower().strip()
        if ":" in netloc:
            netloc = netloc.split(":")[0]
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


def _clean_url(url: str) -> str:
    return url.rstrip(".,;:)]}>")


def analyze_citations(
    df: pd.DataFrame,
    bcom_domains: List[str],
    sister_domains: List[str],
    competitor_names: List[str],
) -> Dict[str, Any]:
    """
    Extract and deduplicate URLs per row (solving inline + footer double-counting),
    classify domains into B.com / Sister / Competitor / Grounding Redirect / 3PP Publisher,
    and link 3PP citations to Own-Brand narrative friction or absence.
    """
    bcom_set = {d.lower().replace("www.", "").strip() for d in bcom_domains if d}
    sister_set = {d.lower().replace("www.", "").strip() for d in sister_domains if d}
    comp_tokens = [
        re.sub(r"[^a-z0-9]", "", normalize_text_key(c))
        for c in competitor_names
        if len(re.sub(r"[^a-z0-9]", "", normalize_text_key(c))) >= 4
    ]

    def classify_domain(dom: str) -> str:
        if not dom:
            return "Other"
        if "vertexaisearch.cloud.google.com" in dom:
            return "Google Grounding Redirect"
        if any(dom == b or dom.endswith("." + b) for b in bcom_set):
            return "B.com (Own)"
        if any(dom == s or dom.endswith("." + s) for s in sister_set):
            return "Sister / Global Brand"
        dom_flat = re.sub(r"[^a-z0-9]", "", dom.split(".")[0])
        if any(tok in dom_flat for tok in comp_tokens):
            return "Competitor Owned"
        return "3PP Publisher"

    citation_records = []
    bucket_counts: Counter = Counter()
    total_unique_row_citations = 0

    raw_resps = df["LLM Response"].fillna("").astype(str).tolist()
    extra_cits = df["Extra_Citations"].fillna("").astype(str).tolist() if "Extra_Citations" in df.columns else [""] * len(df)

    for idx in range(len(df)):
        row = df.iloc[idx]
        text_blob = raw_resps[idx] + " " + extra_cits[idx]
        urls = list(dict.fromkeys(_clean_url(u) for u in URL_RE.findall(text_blob)))
        if not urls:
            continue

        total_unique_row_citations += len(urls)
        own_pres = bool(row.get("own_present", False))
        own_stance = str(row.get("own_stance", ""))
        topic = str(row.get("Topic", ""))
        plat = str(row.get("AI Platform", ""))
        bnb = str(row.get("Branded / Non-Branded", ""))

        for u in urls:
            dom = _decode_domain(u)
            if not dom:
                continue
            bucket = classify_domain(dom)
            bucket_counts[bucket] += 1
            citation_records.append({
                "Domain": dom,
                "URL": u,
                "Bucket": bucket,
                "AI Platform": plat,
                "Topic": topic,
                "Branded / Non-Branded": bnb,
                "Own Present": own_pres,
                "Own Cautioned": own_stance in ("Cautious / Concerns Raised", "Cautioned / Critiqued"),
            })

    cit_df = pd.DataFrame(citation_records)
    if cit_df.empty:
        return {
            "total_citations": 0,
            "bcom_sov_pct": 0.0,
            "sister_sov_pct": 0.0,
            "bucket_summary": pd.DataFrame(columns=["Bucket", "Citations", "Share %"]),
            "domain_summary": pd.DataFrame(),
            "third_party_opportunities": pd.DataFrame(),
            "caution_sources": pd.DataFrame(),
        }

    # Exclude unresolved grounding redirects from real-source denominator option, keep transparent total
    real_cits = cit_df[cit_df["Bucket"] != "Google Grounding Redirect"]
    denom = len(real_cits) if len(real_cits) > 0 else len(cit_df)

    bcom_cnt = int((cit_df["Bucket"] == "B.com (Own)").sum())
    sister_cnt = int((cit_df["Bucket"] == "Sister / Global Brand").sum())
    bcom_sov_pct = round(bcom_cnt / denom * 100, 2) if denom else 0.0
    sister_sov_pct = round(sister_cnt / denom * 100, 2) if denom else 0.0

    bucket_rows = [
        {"Bucket": b, "Citations": c, "Share %": round(c / len(cit_df) * 100, 2)}
        for b, c in bucket_counts.most_common()
    ]
    bucket_summary = pd.DataFrame(bucket_rows)

    domain_summary = (
        cit_df.groupby(["Domain", "Bucket"])
        .agg(
            Citations=("URL", "size"),
            Unique_URLs=("URL", "nunique"),
            Platforms=("AI Platform", "nunique"),
            Own_Present_Pct=("Own Present", lambda s: round(s.mean() * 100, 1)),
            Own_Cautioned_Pct=("Own Cautioned", lambda s: round(s.mean() * 100, 1)),
            Top_Topic=("Topic", lambda s: s.value_counts().index[0] if len(s) else ""),
        )
        .reset_index()
        .sort_values("Citations", ascending=False)
        .reset_index(drop=True)
    )
    domain_summary["Citation Share %"] = (domain_summary["Citations"] / len(cit_df) * 100).round(2)

    # 3PP Outreach Opportunity Targets: high-citation 3PP URLs on Non-Branded prompts where Own Brand is absent
    nb_missing_3pp = cit_df[
        (cit_df["Bucket"] == "3PP Publisher")
        & (cit_df["Branded / Non-Branded"] == "Non-Branded")
        & (~cit_df["Own Present"])
    ]
    if not nb_missing_3pp.empty:
        opp_3pp = (
            nb_missing_3pp.groupby(["Domain", "URL"])
            .agg(
                Citations_Without_Own=("URL", "size"),
                Platforms=("AI Platform", "nunique"),
                Top_Topic=("Topic", lambda s: s.value_counts().index[0]),
            )
            .reset_index()
            .sort_values("Citations_Without_Own", ascending=False)
            .head(50)
            .reset_index(drop=True)
        )
    else:
        opp_3pp = pd.DataFrame(columns=["Domain", "URL", "Citations_Without_Own", "Platforms", "Top_Topic"])

    # Narrative-to-Source Linker: 3PP domains most frequently cited when Own Brand is Cautioned / Critiqued
    caut_3pp = cit_df[(cit_df["Bucket"] == "3PP Publisher") & (cit_df["Own Cautioned"])]
    if not caut_3pp.empty:
        caution_sources = (
            caut_3pp.groupby(["Domain"])
            .agg(
                Citations_In_Cautioned_Rows=("URL", "size"),
                Unique_URLs=("URL", "nunique"),
                Top_Topic=("Topic", lambda s: s.value_counts().index[0]),
                Sample_URL=("URL", "first"),
            )
            .reset_index()
            .sort_values("Citations_In_Cautioned_Rows", ascending=False)
            .head(30)
            .reset_index(drop=True)
        )
    else:
        caution_sources = pd.DataFrame(
            columns=["Domain", "Citations_In_Cautioned_Rows", "Unique_URLs", "Top_Topic", "Sample_URL"]
        )

    return {
        "total_citations": len(cit_df),
        "bcom_sov_pct": bcom_sov_pct,
        "sister_sov_pct": sister_sov_pct,
        "bucket_summary": bucket_summary,
        "domain_summary": domain_summary,
        "third_party_opportunities": opp_3pp,
        "caution_sources": caution_sources,
    }
