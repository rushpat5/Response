"""View 5: Guide & Terms — Searchable Plain-English Glossary & Visual Highlight Legend."""
from __future__ import annotations

import html
import streamlit as st

from core.loader import load_json_config
from ui.styles import render_section


def render_guide_view(own_brand: str) -> None:
    glossary = load_json_config("glossary.json")

    # 1. Visual Legend Card (Highlight Colors & Status Pills)
    with st.container(border=True):
        render_section(
            "Quick Reading Legend — Highlights & Badges",
            "How colors and highlights work across every answer reader and table in this tool",
        )
        st.markdown(
            f"""
            <div class="legend-row">
                <div class="legend-item">
                    <span style="background:#DCFCE7;color:#166534;font-weight:700;padding:2px 8px;border-radius:5px;">{html.escape(own_brand)}</span>
                    <span>Our brand mentioned in the answer</span>
                </div>
                <div class="legend-item">
                    <span style="background:#FEF3C7;color:#92400E;font-weight:600;padding:2px 8px;border-radius:5px;">Competitor</span>
                    <span>Tracked rival brand mentioned</span>
                </div>
                <div class="legend-item">
                    <span style="border-bottom:2px solid #2563EB;background:#EFF6FF;padding:1px 6px;border-radius:3px;">recommended</span>
                    <span>Recommendation / praise language</span>
                </div>
                <div class="legend-item">
                    <span style="border-bottom:2px solid #E11D48;background:#FFF1F2;padding:1px 6px;border-radius:3px;">no independent proof</span>
                    <span>AI pushback, caveat, or price/ingredient friction</span>
                </div>
            </div>
            <div class="legend-row" style="margin-top:8px;">
                <div class="legend-item"><span class="pill-rose">Red Pill</span><span>Gap, shutout, blocker site, or pushback to fix</span></div>
                <div class="legend-item"><span class="pill-amber">Amber Pill</span><span>Caution, ghost citation, small sample, or volatility</span></div>
                <div class="legend-item"><span class="pill-green">Green Pill</span><span>Win, kingmaker site, or strong consistency</span></div>
                <div class="legend-item"><span class="pill-blue">Blue Pill</span><span>Neutral context, engine DNA, or educational advice</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # 2. Searchable Complete Glossary
    with st.container(border=True):
        render_section(
            "Complete Plain-English Glossary of Terms",
            "Every metric, label, and GEO concept used in this workbench — written for both agency teams and clients",
        )
        search_q = st.text_input(
            "Filter terms:",
            placeholder="Search any term (e.g. Ghost Citation, Shutout, Volatile, Blocker, L4L, Pushback...)",
            key="gloss_search",
            label_visibility="collapsed",
        ).strip().lower()

        shown_any = False
        for sec_key, sec_data in glossary.items():
            matched_items = [
                it for it in sec_data.get("items", [])
                if not search_q
                or search_q in it["term"].lower()
                or search_q in it["definition"].lower()
                or search_q in it["action"].lower()
            ]
            if not matched_items:
                continue
            shown_any = True
            st.markdown(f'<div style="font-size:0.96rem;font-weight:800;color:#111827;margin:18px 0 8px 0;">{html.escape(sec_data["title"])}</div>', unsafe_allow_html=True)

            cards = []
            for item in matched_items:
                b_cls = {"rose": "pill-rose", "amber": "pill-amber", "green": "pill-green", "blue": "pill-blue"}.get(item.get("badge", "blue"), "pill-slate")
                cards.append(
                    f'<div class="term-card-white">'
                    f'<div class="term-head"><span class="{b_cls}">{html.escape(item["term"])}</span></div>'
                    f'<div class="term-def">{html.escape(item["definition"])}</div>'
                    f'<div class="term-act"><strong>Why it matters / What to do:</strong> {html.escape(item["action"])}</div>'
                    f'</div>'
                )
            st.markdown(f'<div class="term-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

        if not shown_any:
            st.info(f"No terms matched '{search_q}'. Clear the search box to view all terms.")
