"""Plain-English Executive Storytelling & 'Surprises & Opportunities' generator."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


def build_whats_happening_story(
    df: pd.DataFrame,
    kpis: Dict[str, Any],
    own_brand: str,
    run_comp: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Generate 3-4 crisp, plain-English headline bullets for Tab 1."""
    if df.empty or not kpis:
        return ["Upload data or widen your filters to see the executive summary."]

    bullets: List[str] = []
    pres_v = kpis["presence"]["value"]
    pos1_v = kpis["pos1"]["value"]
    rec_m = kpis["rec_when_mentioned"]

    # Bullet 1: Overall visibility & recommendation
    bullets.append(
        f"**Overall visibility:** **{own_brand}** appears in **{pres_v}%** of AI answers across these "
        f"{kpis['rows']:,} responses. When AI mentions {own_brand}, it names us **first {pos1_v}% of the time** "
        f"and actively recommends us **{rec_m}% of the time**."
    )

    # Bullet 2: Branded vs Generic (Non-Branded) gap
    br = df[df["Branded / Non-Branded"] == "Branded"]
    nb = df[df["Branded / Non-Branded"] == "Non-Branded"]
    if not br.empty and not nb.empty:
        br_p = round(br["own_present"].mean() * 100, 1)
        nb_p = round(nb["own_present"].mean() * 100, 1)
        comp_only = round(((~nb["own_present"]) & (nb["num_brands_found"] >= 1)).mean() * 100, 1)
        bullets.append(
            f"**Where the gap is:** On questions that name our brand, {own_brand} appears **{br_p}%** of the time. "
            f"On generic shopping questions (no brand asked), visibility is **{nb_p}%** — and AI recommends a competitor "
            f"without mentioning us in **{comp_only}%** of those answers."
        )

    # Bullet 3: Best vs Weakest AI Platform
    plat_vis = df.groupby("AI Platform")["own_present"].mean().mul(100).round(1).sort_values(ascending=False)
    if len(plat_vis) >= 2:
        best_p, best_v = plat_vis.index[0], plat_vis.iloc[0]
        worst_p, worst_v = plat_vis.index[-1], plat_vis.iloc[-1]
        bullets.append(
            f"**Platform spread:** **{best_p}** shows {own_brand} most often (**{best_v}%**), "
            f"while **{worst_p}** shows us least (**{worst_v}%**)."
        )

    # Bullet 4: Fair run-over-run movement if comparing 2 runs
    if run_comp and run_comp["meta"]["l4l_rows"] > 0:
        da, db = run_comp["date_a"], run_comp["date_b"]
        delta = round(run_comp["metrics_b"]["pres"] - run_comp["metrics_a"]["pres"], 1)
        direction = "up" if delta > 0 else ("down" if delta < 0 else "flat")
        sign = "+" if delta > 0 else ""
        note = ""
        if not run_comp["model_switches"].empty:
            plats_up = ", ".join(run_comp["model_switches"]["AI Platform"].unique().tolist())
            note = f" *(Note: {plats_up} upgraded their AI models between these dates.)*"
        bullets.append(
            f"**Trend ({da} → {db}):** On the exact same **{run_comp['meta']['common_prompts']:,} questions**, "
            f"{own_brand} visibility is **{direction} ({sign}{delta} pts)**.{note}"
        )

    return bullets


def build_why_story(
    df: pd.DataFrame,
    own_brand: str,
    mat_df: pd.DataFrame,
    citations_res: Dict[str, Any],
) -> List[str]:
    """Generate 3 plain-English bullets explaining WHY AI presents our brand this way."""
    bullets: List[str] = []
    pres = df[df["own_present"]]
    if pres.empty:
        return [f"{own_brand} was not mentioned in this filtered selection."]

    stance_pcts = pres["own_stance"].value_counts(normalize=True).mul(100).round(1)
    rec_tot = round(stance_pcts.get("Strongly Recommended", 0.0) + stance_pcts.get("Recommended (With a 'But...')", 0.0), 1)
    caut_v = stance_pcts.get("Cautious / Concerns Raised", 0.0)
    bullets.append(
        f"**How AI frames {own_brand}:** When mentioned, AI recommends us in **{rec_tot}%** of answers, "
        f"gives a neutral factual mention in **{stance_pcts.get('Neutral Mention', 0.0)}%**, and adds "
        f"a caution or concern (e.g. price, lotion/perfume, or reviews) in **{caut_v}%**."
    )

    if not mat_df.empty and own_brand in mat_df["Brand"].values:
        tcols = [c for c in mat_df.columns if c not in ("Brand", "Type", "Mentions Analyzed")]
        own_row = mat_df[mat_df["Brand"] == own_brand].iloc[0]
        ranked = sorted([(t, float(own_row[t])) for t in tcols], key=lambda x: -x[1])
        top2 = [f"**{t}** ({v:.0f}%)" for t, v in ranked[:2] if v > 0]
        if top2:
            bullets.append(f"**What AI talks about most with {own_brand}:** {' and '.join(top2)} appear most often in sentences describing our brand.")

    caut_3pp = citations_res.get("caution_sources", pd.DataFrame())
    if not caut_3pp.empty:
        top_doms = ", ".join(f"`{d}`" for d in caut_3pp["Domain"].head(3).tolist())
        bullets.append(
            f"**Sources shaping caution:** When AI raises concerns about {own_brand}, the external websites "
            f"it cites most often are {top_doms}."
        )
    elif citations_res.get("total_citations", 0) > 0:
        bullets.append(
            f"**Website influence:** Our own brand website accounts for **{citations_res['bcom_sov_pct']}%** "
            f"of links AI cites — meaning external parenting sites, reviewers, and retailers drive the vast majority of what AI reads."
        )

    return bullets


def build_competitor_story(
    own_brand: str,
    bench_df: pd.DataFrame,
    comention_df: pd.DataFrame,
    lanes_df: pd.DataFrame,
) -> List[str]:
    """Generate 3 plain-English bullets summarizing the competitor threat."""
    bullets: List[str] = []
    comps = bench_df[bench_df["Type"] == "Competitor"] if not bench_df.empty else pd.DataFrame()
    if comps.empty:
        return ["No competitors found in this filtered slice. Check Tab 5 to review discovered brands."]

    top_comp = comps.iloc[0]
    bullets.append(
        f"**Biggest rival in AI answers:** **{top_comp['Brand']}** is the most visible competitor "
        f"(appearing in **{top_comp['Mentioned In (%)']}%** of answers and recommended **{top_comp['Recommended When Mentioned (%)']}%** of the time when named)."
    )

    if not comention_df.empty and comention_df["Takes #1 Spot on Generic Questions"].sum() > 0:
        top_disp = comention_df.iloc[0]
        bullets.append(
            f"**Top #1 stealer on generic questions:** **{top_disp['Competitor']}** takes the #1 spot on "
            f"**{int(top_disp['Takes #1 Spot on Generic Questions']):,}** generic answers where {own_brand} is absent or ranked lower."
        )

    if not lanes_df.empty:
        comp_lanes = lanes_df[lanes_df["Role"] == "Competitor"].head(3)
        lane_bits = [f"**{r['Brand']}** → *{r['What AI Associates It With Most']}*" for _, r in comp_lanes.iterrows()]
        if lane_bits:
            bullets.append("**How competitors differentiate in AI:** " + " • ".join(lane_bits))

    return bullets


def build_surprises_cards(
    df: pd.DataFrame,
    own_brand: str,
    sister_brands: List[str],
    audit: Dict[str, Any],
    citations_res: Dict[str, Any],
    run_comp: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Build client-friendly 'Things You Might Not Have Thought Of' insight cards."""
    cards: List[Dict[str, str]] = []
    if df.empty:
        return cards

    # 1. The Invisible "No-Brand" Half
    nb = df[df["Branded / Non-Branded"] == "Non-Branded"]
    if not nb.empty:
        agnostic_pct = round((nb["num_brands_found"] == 0).mean() * 100, 1)
        if agnostic_pct >= 15:
            cards.append({
                "badge": "Content Opportunity",
                "title": f"{agnostic_pct}% of generic questions name ZERO brands",
                "body": (
                    f"Over {'half' if agnostic_pct >= 50 else 'a big share'} of non-branded parenting questions "
                    "get pure educational advice with no product recommendations. You can't win these with product pages alone — "
                    "you win them by having authoritative parenting guides on your brand site that AI cites as a trusted source."
                ),
            })

    # 2. Global / Sister Brand Spillover (e.g., Pampers / pamperslatam.com appearing in Spain!)
    sis_sov = citations_res.get("sister_sov_pct", 0.0)
    sis_mentions = 0
    for sb in sister_brands:
        if sb and sb.lower() != own_brand.lower():
            sis_mentions += int(df["brands_found"].str.contains(sb, case=False, na=False).sum())
    sis_pct = round(sis_mentions / len(df) * 100, 1) if len(df) else 0.0
    if sis_pct >= 3.0 or sis_sov >= 0.5:
        sis_label = ", ".join(sister_brands)
        cards.append({
            "badge": "Hidden Leakage",
            "title": f"Global brand spillover: '{sis_label}' appears in {sis_pct}% of local answers",
            "body": (
                f"AI is pulling global content ({sis_label} brand mentions and {sis_sov}% of citations from international P&G domains) "
                f"into this local market instead of exclusively showing **{own_brand}** and your local website. "
                "Strengthening local hreflang, local FAQ content, and local 3rd-party coverage helps capture this demand locally."
            ),
        })

    # 3. Silent AI Model Upgrades (not everything is SEO!)
    if not audit["model_switches"].empty:
        sw = audit["model_switches"]
        plats = ", ".join(sw["AI Platform"].unique().tolist())
        cards.append({
            "badge": "AI Platform Shift",
            "title": f"{len(sw)} behind-the-scenes AI model update(s) detected",
            "body": (
                f"**{plats}** silently upgraded their underlying AI models between runs. "
                "Model updates often change answer length, formatting (tables vs. prose), and how cautious AI sounds — "
                "so check the Platform Shift table before attributing every KPI swing to SEO or competitor activity."
            ),
        })

    # 4. Data Fairness Catch (Missing responses / prompt churn)
    if audit["error_rows"] > 0 or audit["dup_rows"] > 0:
        cards.append({
            "badge": "Data Quality Protected",
            "title": f"We automatically protected your numbers from {audit['error_rows']:,} blank/failed AI answers",
            "body": (
                f"The raw export contained **{audit['error_rows']:,}** failed/blank responses (such as 'No Response') "
                f"and **{audit['dup_rows']:,}** duplicate entries. Excluding these prevents artificial drops in visibility "
                "when an AI platform had a temporary outage during data collection."
            ),
        })

    # 5. Quick-Win 3rd-Party Outreach
    opp_3pp = citations_res.get("third_party_opportunities", pd.DataFrame())
    if not opp_3pp.empty:
        top_site = opp_3pp.iloc[0]["Domain"]
        cards.append({
            "badge": "PR / 3PP Quick Win",
            "title": f"AI relies on external articles where {own_brand} is missing (led by {top_site})",
            "body": (
                f"We found **{len(opp_3pp)}** high-impact third-party articles cited on generic questions where "
                f"**{own_brand} isn't mentioned at all**. Getting featured or updated in the top 10–15 of these "
                "articles is one of the fastest ways to lift AI recommendations."
            ),
        })

    # 6. Platform Personality Gap (Hedging vs Shortlists)
    plat_hedge = df.groupby("AI Platform")["has_hedging"].mean().mul(100).round(1)
    if len(plat_hedge) >= 2:
        most_h = plat_hedge.idxmax()
        cards.append({
            "badge": "AI Behavior Quirk",
            "title": f"{most_h} hedges most ('depends on your baby' in {plat_hedge[most_h]:.0f}% of answers)",
            "body": (
                "Different AI platforms answer the exact same parenting question differently — some build categorized "
                "'Best for X' shopping lists while others hedge or pick a single brand. Winning across all platforms "
                "means owning clear use-case labels (like *Best for Overnight* or *Best for Sensitive Skin*)."
            ),
        })

    return cards
