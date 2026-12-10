"""Modern Executive SaaS design system & clean HTML components for Streamlit."""
from __future__ import annotations

import html
import re
from typing import Dict, List, Optional

import streamlit as st

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def inject_studio_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }

        /* Hide default Streamlit chrome & tighten top spacing */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        [data-testid="stDecoration"] {display: none;}
        .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 3rem !important;
            max-width: 1260px !important;
        }

        /* Clean Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem !important;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding-bottom: 14px;
            margin-bottom: 14px;
            border-bottom: 1px solid #F1F5F9;
        }
        .sidebar-logo {
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: linear-gradient(135deg, #2563EB, #1D4ED8);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 0.95rem;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25);
        }
        .sidebar-title {
            font-size: 0.98rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        .sidebar-sub {
            font-size: 0.74rem;
            color: #64748B;
            font-weight: 500;
        }

        /* Modern Segmented Pill Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #EEF2F6;
            padding: 5px;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            margin-bottom: 1.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 40px;
            border-radius: 9px !important;
            padding: 0 18px !important;
            font-weight: 600 !important;
            font-size: 0.87rem !important;
            color: #475569 !important;
            background-color: transparent !important;
            border: none !important;
            transition: all 0.15s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #0F172A !important;
            background-color: rgba(255, 255, 255, 0.55) !important;
        }
        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08), 0 1px 2px rgba(15, 23, 42, 0.04) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #1E3A5F 100%);
            border-radius: 16px;
            padding: 24px 28px;
            color: #FFFFFF;
            margin-bottom: 18px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }
        .hero-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93C5FD;
            margin-bottom: 4px;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.88rem;
            color: #CBD5E1;
            margin-top: 5px;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .hero-pill {
            background: rgba(255, 255, 255, 0.11);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #F8FAFC;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 6px 12px;
            border-radius: 999px;
            backdrop-filter: blur(6px);
        }

        /* Executive Story Brief Card */
        .brief-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .brief-header {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #2563EB;
            margin-bottom: 10px;
        }
        .brief-list {
            margin: 0;
            padding-left: 18px;
            color: #334155;
            font-size: 0.93rem;
            line-height: 1.62;
        }
        .brief-list li {
            margin-bottom: 6px;
        }
        .brief-list li:last-child {
            margin-bottom: 0;
        }

        /* KPI Stat Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            height: 100%;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.07);
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            gap: 8px;
        }
        .kpi-label {
            font-size: 0.81rem;
            font-weight: 600;
            color: #475569;
        }
        .kpi-value {
            font-size: 2.05rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.03em;
            font-variant-numeric: tabular-nums;
            line-height: 1.1;
        }
        .kpi-meta {
            font-size: 0.77rem;
            color: #64748B;
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid #F1F5F9;
        }
        .pill-green {
            background: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
            font-size: 0.71rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
            white-space: nowrap;
        }
        .pill-amber {
            background: #FFFBEB;
            color: #B45309;
            border: 1px solid #FDE68A;
            font-size: 0.71rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
            white-space: nowrap;
        }
        .pill-red {
            background: #FEF2F2;
            color: #B91C1C;
            border: 1px solid #FECACA;
            font-size: 0.71rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
            white-space: nowrap;
        }
        .pill-blue {
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            font-size: 0.71rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
            white-space: nowrap;
        }

        /* Section Title & Card Wrappers */
        .sec-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin: 4px 0 2px 0;
            letter-spacing: -0.01em;
        }
        .sec-sub {
            font-size: 0.83rem;
            color: #64748B;
            margin-bottom: 12px;
        }

        /* Surprise / Insight Cards */
        .insight-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .insight-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
            margin: 8px 0 6px 0;
            line-height: 1.3;
        }
        .insight-body {
            font-size: 0.86rem;
            color: #475569;
            line-height: 1.58;
        }

        /* Matchup Cards & Keyword Chips */
        .match-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 20px 22px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .match-card-own {
            border-top: 4px solid #2563EB;
        }
        .match-card-rival {
            border-top: 4px solid #F59E0B;
        }
        .chip {
            display: inline-block;
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
            font-size: 0.77rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
            margin: 3px 4px 3px 0;
        }
        .quote-box {
            background: #F8FAFC;
            border-left: 3px solid #CBD5E1;
            border-radius: 0 8px 8px 0;
            padding: 9px 12px;
            margin-top: 8px;
            font-size: 0.83rem;
            color: #334155;
            line-height: 1.5;
        }

        /* Trend Strip Cards */
        .delta-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 14px 16px;
        }
        .delta-label {
            font-size: 0.77rem;
            font-weight: 600;
            color: #64748B;
        }
        .delta-val {
            font-size: 1.45rem;
            font-weight: 800;
            color: #0F172A;
            margin: 3px 0;
            font-variant-numeric: tabular-nums;
        }
        .delta-up { color: #059669; font-weight: 700; font-size: 0.8rem; }
        .delta-down { color: #DC2626; font-weight: 700; font-size: 0.8rem; }
        .delta-flat { color: #64748B; font-weight: 600; font-size: 0.8rem; }

        /* Landing Empty State */
        .welcome-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 14px;
            margin-top: 16px;
        }
        @media (max-width: 900px) {
            .welcome-grid { grid-template-columns: repeat(2, 1fr); }
        }
        .welcome-tile {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .welcome-num {
            font-size: 0.72rem;
            font-weight: 800;
            color: #2563EB;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 6px;
        }
        .welcome-h {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 6px;
        }
        .welcome-p {
            font-size: 0.83rem;
            color: #64748B;
            line-height: 1.5;
        }

        /* Cleaner Dataframes */
        [data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid #E2E8F0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _md_inline_to_html(text: str) -> str:
    """Safely convert simple **bold**, *italic*, and `code` inside plain-English bullets to HTML."""
    s = html.escape(text)
    s = re.sub(r"\*\*(.+?)\*\*", r'<strong style="color:#0F172A;">\1</strong>', s)
    s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
    s = re.sub(r"`(.+?)`", r'<code style="background:#F1F5F9;padding:1px 5px;border-radius:4px;font-size:0.84em;color:#0F172A;">\1</code>', s)
    return s


def render_hero_banner(
    brand: str,
    market_label: str,
    report_date: str,
    scope_label: str,
    row_count: int,
) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <div class="hero-eyebrow">AI Search Visibility &amp; Brand Narrative Report</div>
                <div class="hero-title">{html.escape(brand)} — {html.escape(market_label)}</div>
                <div class="hero-subtitle">How ChatGPT, Gemini, Perplexity, Claude &amp; Google AI present your brand vs. competitors</div>
            </div>
            <div class="hero-pills">
                <span class="hero-pill">Date: {html.escape(report_date)}</span>
                <span class="hero-pill">{html.escape(scope_label)}</span>
                <span class="hero-pill">{row_count:,} AI Answers</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_brief_card(title: str, bullets: List[str]) -> None:
    items = "".join(f"<li>{_md_inline_to_html(b)}</li>" for b in bullets)
    st.markdown(
        f"""
        <div class="brief-card">
            <div class="brief-header">{html.escape(title)}</div>
            <ul class="brief-list">{items}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value_str: str,
    status_label: str,
    color_key: str,
    footer_line: str,
) -> None:
    pill_cls = {"green": "pill-green", "amber": "pill-amber", "red": "pill-red"}.get(color_key, "pill-blue")
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{html.escape(label)}</span>
                <span class="{pill_cls}">{html.escape(status_label)}</span>
            </div>
            <div class="kpi-value">{html.escape(value_str)}</div>
            <div class="kpi-meta">{html.escape(footer_line)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_delta_card(label: str, current_str: str, delta_val: float, invert: bool = False) -> None:
    if abs(delta_val) < 0.05:
        d_html = '<span class="delta-flat">No change (0.0 pts)</span>'
    else:
        is_good = (delta_val < 0) if invert else (delta_val > 0)
        cls = "delta-up" if is_good else "delta-down"
        arrow = "▲" if delta_val > 0 else "▼"
        d_html = f'<span class="{cls}">{arrow} {delta_val:+.1f} pts vs earlier run</span>'
    st.markdown(
        f"""
        <div class="delta-card">
            <div class="delta-label">{html.escape(label)}</div>
            <div class="delta-val">{html.escape(current_str)}</div>
            {d_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="sec-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="sec-title">{html.escape(title)}</div>{sub_html}', unsafe_allow_html=True)
