"""Editorial SaaS Design System — 100% immune to Chrome/Streamlit Dark Mode, zero black canvas tables."""
from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import streamlit as st

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def inject_editorial_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            color-scheme: light !important;
        }

        html, body, .stApp, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            -webkit-font-smoothing: antialiased;
        }

        /* =====================================================================
           CANVAS & HEADER — CRISP WARM ALABASTER (#F6F7F9)
           ===================================================================== */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"] {
            background-color: #F6F7F9 !important;
            color: #111827 !important;
        }

        header[data-testid="stHeader"] {
            background-color: #F6F7F9 !important;
            border-bottom: 1px solid #E5E7EB !important;
        }
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        header[data-testid="stHeader"] span {
            color: #4B5563 !important;
            fill: #4B5563 !important;
        }

        #MainMenu, footer, [data-testid="stDecoration"] { display: none !important; }

        .block-container {
            padding-top: 2.1rem !important;
            padding-bottom: 3.5rem !important;
            max-width: 1180px !important;
        }

        /* Global readable light-mode text */
        .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stMarkdownContainer"] p {
            color: #1F2937 !important;
        }
        [data-testid="stCaptionContainer"] p {
            color: #6B7280 !important;
        }
        /* Fix dark inline code pills from Streamlit dark mode! */
        .stApp code, [data-testid="stMarkdownContainer"] code, [data-testid="stCaptionContainer"] code {
            background-color: #EEF2FF !important;
            color: #1E40AF !important;
            border: 1px solid #DBEAFE !important;
            padding: 2px 7px !important;
            border-radius: 6px !important;
            font-size: 0.8em !important;
            font-weight: 500 !important;
        }

        /* =====================================================================
           SIDEBAR — PURE WHITE WITH CRISP HAIRLINE BORDER
           ===================================================================== */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E5E7EB !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.4rem !important;
        }
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] small {
            color: #374151 !important;
        }

        /* File Uploader — Soft Editorial Dropzone */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #F9FAFB !important;
            border: 1.5px dashed #CBD5E1 !important;
            border-radius: 12px !important;
            padding: 16px !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #2563EB !important;
            background-color: #EFF6FF !important;
        }
        [data-testid="stFileUploaderDropzone"] div,
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small {
            color: #4B5563 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border: 1px solid #D1D5DB !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }

        /* =====================================================================
           FIX BASEWEB SELECTBOXES, INPUTS & DROPDOWNS (NO DARK BOX, NO CLIPPING!)
           ===================================================================== */
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border: 1px solid #D1D5DB !important;
            border-radius: 10px !important;
            min-height: 42px !important;
            padding-top: 2px !important;
            padding-bottom: 2px !important;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.04) !important;
        }
        div[data-baseweb="select"] > div:hover {
            border-color: #9CA3AF !important;
        }
        div[data-baseweb="select"] * {
            color: #111827 !important;
            background-color: transparent !important;
        }
        div[data-baseweb="select"] svg {
            fill: #6B7280 !important;
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: #FFFFFF !important;
            border: 1px solid #D1D5DB !important;
            border-radius: 10px !important;
            min-height: 40px !important;
        }
        div[data-baseweb="input"] input {
            color: #111827 !important;
            background-color: #FFFFFF !important;
            -webkit-text-fill-color: #111827 !important;
        }
        /* Dropdown popover list */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border-radius: 10px !important;
            box-shadow: 0 10px 25px rgba(17, 24, 39, 0.12) !important;
        }
        ul[data-baseweb="menu"] li {
            background-color: #FFFFFF !important;
            color: #111827 !important;
        }
        ul[data-baseweb="menu"] li:hover,
        ul[data-baseweb="menu"] li[aria-selected="true"] {
            background-color: #EFF6FF !important;
            color: #1D4ED8 !important;
        }

        /* Radio, Checkbox, Toggle, Expander, Bordered Cards */
        [data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 12px !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {
            color: #111827 !important;
            font-weight: 600 !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 16px !important;
            box-shadow: 0 1px 3px rgba(17, 24, 39, 0.04) !important;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            min-height: 40px !important;
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border: 1px solid #D1D5DB !important;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB, #1D4ED8) !important;
            color: #FFFFFF !important;
            border: none !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25) !important;
        }
        .stButton > button[kind="primary"] p {
            color: #FFFFFF !important;
        }

        /* =====================================================================
           FLOATING EDITORIAL PILL NAVIGATION TABS
           ===================================================================== */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background-color: #ECEFF3 !important;
            padding: 5px;
            border-radius: 14px;
            border: 1px solid #E5E7EB;
            margin-bottom: 1.4rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: 42px;
            border-radius: 10px !important;
            padding: 0 20px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            color: #4B5563 !important;
            background-color: transparent !important;
            border: none !important;
        }
        .stTabs [data-baseweb="tab"] p { color: #4B5563 !important; }
        .stTabs [data-baseweb="tab"]:hover { background-color: rgba(255,255,255,0.7) !important; }
        .stTabs [aria-selected="true"] {
            background-color: #FFFFFF !important;
            box-shadow: 0 1px 3px rgba(17, 24, 39, 0.08), 0 1px 2px rgba(17, 24, 39, 0.04) !important;
        }
        .stTabs [aria-selected="true"] p { color: #111827 !important; font-weight: 700 !important; }
        .stTabs [data-baseweb="tab-highlight"] { display: none !important; }

        /* =====================================================================
           BESPOKE EDITORIAL COMPONENTS
           ===================================================================== */
        .sb-brand {
            display: flex; align-items: center; gap: 11px;
            padding-bottom: 16px; margin-bottom: 16px;
            border-bottom: 1px solid #F3F4F6;
        }
        .sb-mark {
            width: 36px; height: 36px; border-radius: 10px;
            background: linear-gradient(135deg, #111827, #2563EB);
            color: #FFFFFF !important; font-weight: 800; font-size: 0.9rem;
            display: flex; align-items: center; justify-content: center;
            box-shadow: 0 3px 8px rgba(37, 99, 235, 0.22);
        }
        .sb-title { font-size: 0.98rem; font-weight: 800; color: #111827 !important; letter-spacing: -0.02em; }
        .sb-sub { font-size: 0.74rem; color: #6B7280 !important; }

        .top-header {
            display: flex; justify-content: space-between; align-items: flex-end;
            flex-wrap: wrap; gap: 12px;
            margin-bottom: 18px;
            padding-bottom: 14px;
            border-bottom: 1px solid #E5E7EB;
        }
        .top-eyebrow {
            font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.08em; color: #2563EB !important; margin-bottom: 4px;
        }
        .top-h1 {
            font-size: 1.75rem; font-weight: 800; color: #111827 !important;
            letter-spacing: -0.03em; line-height: 1.15; margin: 0;
        }
        .top-meta { display: flex; gap: 8px; flex-wrap: wrap; }
        .meta-pill {
            background: #FFFFFF; border: 1px solid #E5E7EB; color: #374151 !important;
            font-size: 0.78rem; font-weight: 600; padding: 6px 12px; border-radius: 999px;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03);
        }

        /* Editorial Metric Strip */
        .stat-card {
            background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 14px;
            padding: 18px 20px; box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03);
            height: 100%;
        }
        .stat-label { font-size: 0.78rem; font-weight: 600; color: #6B7280 !important; margin-bottom: 6px; }
        .stat-row { display: flex; align-items: baseline; gap: 10px; }
        .stat-num { font-size: 1.95rem; font-weight: 800; color: #111827 !important; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
        .stat-sub { font-size: 0.78rem; color: #6B7280 !important; margin-top: 6px; line-height: 1.4; }

        /* Soft Status Pills */
        .pill-rose { background: #FFF1F2; color: #BE123C !important; border: 1px solid #FECDD3; font-size: 0.72rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; display: inline-block; }
        .pill-amber { background: #FFFBEB; color: #B45309 !important; border: 1px solid #FDE68A; font-size: 0.72rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; display: inline-block; }
        .pill-green { background: #ECFDF5; color: #047857 !important; border: 1px solid #A7F3D0; font-size: 0.72rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; display: inline-block; }
        .pill-blue { background: #EFF6FF; color: #1D4ED8 !important; border: 1px solid #BFDBFE; font-size: 0.72rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; display: inline-block; }
        .pill-slate { background: #F3F4F6; color: #374151 !important; border: 1px solid #E5E7EB; font-size: 0.72rem; font-weight: 600; padding: 2px 9px; border-radius: 999px; display: inline-block; margin: 2px 4px 2px 0; }

        /* Editorial HTML Table (REPLACES UGLY BLACK st.dataframe!) */
        .ed-table-wrap {
            width: 100%; overflow-x: auto; border-radius: 12px;
            border: 1px solid #E5E7EB; background: #FFFFFF;
        }
        table.ed-table {
            width: 100%; border-collapse: collapse; font-size: 0.85rem;
            background: #FFFFFF; color: #1F2937 !important;
        }
        table.ed-table thead th {
            text-align: left; font-size: 0.72rem; font-weight: 700;
            text-transform: uppercase; letter-spacing: 0.05em;
            color: #6B7280 !important; background: #F9FAFB;
            padding: 12px 14px; border-bottom: 1px solid #E5E7EB;
            white-space: nowrap;
        }
        table.ed-table tbody td {
            padding: 12px 14px; border-bottom: 1px solid #F3F4F6;
            color: #1F2937 !important; vertical-align: middle;
        }
        table.ed-table tbody tr:last-child td { border-bottom: none; }
        table.ed-table tbody tr:hover td { background-color: #F9FAFB; }
        table.ed-table a { color: #2563EB !important; text-decoration: none; font-weight: 600; }
        table.ed-table a:hover { text-decoration: underline; }

        /* Inline Progress Bar inside HTML Table */
        .bar-cell { display: flex; align-items: center; gap: 10px; min-width: 130px; }
        .bar-track { flex: 1; height: 7px; background: #F3F4F6; border-radius: 999px; overflow: hidden; }
        .bar-fill-rose { height: 100%; background: #E11D48; border-radius: 999px; }
        .bar-fill-green { height: 100%; background: #059669; border-radius: 999px; }
        .bar-fill-blue { height: 100%; background: #2563EB; border-radius: 999px; }
        .bar-val { font-weight: 700; font-size: 0.82rem; color: #111827 !important; min-width: 40px; text-align: right; font-variant-numeric: tabular-nums; }

        /* Magazine Answer Reader (Real Markdown formatting, zero clutter!) */
        .answer-reader {
            font-size: 0.9rem; line-height: 1.68; max-height: 460px; overflow-y: auto;
            padding: 18px 22px; border: 1px solid #E5E7EB; border-radius: 12px;
            background: #FFFFFF; color: #1F2937 !important;
        }
        .answer-reader .ar-h {
            font-size: 0.95rem; font-weight: 700; color: #111827 !important;
            margin: 14px 0 6px 0;
        }
        .answer-reader .ar-p {
            margin: 0 0 10px 0; color: #1F2937 !important;
        }
        .answer-reader .ar-ul {
            margin: 4px 0 12px 0; padding-left: 20px; color: #1F2937 !important;
        }
        .answer-reader .ar-ul li {
            margin-bottom: 6px; color: #1F2937 !important;
        }

        /* Editorial Quote & Contrast Cards */
        .quote-card {
            background: #FFFFFF; border: 1px solid #E5E7EB; border-left: 3px solid #2563EB;
            border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;
        }
        .quote-card-rose { border-left-color: #E11D48; background: #FFFAFA; }
        .quote-meta { font-size: 0.75rem; font-weight: 600; color: #6B7280 !important; margin-bottom: 5px; }
        .quote-txt { font-size: 0.88rem; color: #1F2937 !important; line-height: 1.6; }

        .vs-panel {
            background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 14px;
            padding: 18px 20px; height: 100%;
        }
        .vs-panel-own { border-top: 3px solid #2563EB; }
        .vs-panel-rival { border-top: 3px solid #D97706; }

        .sec-h { font-size: 1.06rem; font-weight: 700; color: #111827 !important; letter-spacing: -0.01em; margin: 0 0 2px 0; }
        .sec-p { font-size: 0.83rem; color: #6B7280 !important; margin: 0 0 14px 0; }

        /* Source Domain Chips */
        .src-strip { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 12px 0; align-items: center; }
        .src-chip {
            background: #F3F4F6; color: #374151 !important; border: 1px solid #E5E7EB;
            font-size: 0.74rem; font-weight: 600; padding: 3px 9px; border-radius: 6px;
        }
        .src-chip-new { background: #ECFDF5; color: #047857 !important; border: 1px solid #A7F3D0; }
        .src-chip-drop { background: #FFF1F2; color: #BE123C !important; border: 1px solid #FECDD3; }

        /* Split Ratio Bar (Us vs Rival Named First) */
        .split-bar {
            display: flex; width: 100%; height: 12px; border-radius: 999px;
            overflow: hidden; background: #F3F4F6; margin: 10px 0 6px 0;
        }
        .split-own { background: #2563EB; height: 100%; }
        .split-rival { background: #F59E0B; height: 100%; }

        /* Landing Grid */
        .hero-empty {
            background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 18px;
            padding: 36px 32px; text-align: center; margin-bottom: 20px;
            box-shadow: 0 4px 18px rgba(17, 24, 39, 0.04);
        }
        .hero-empty-h { font-size: 1.85rem; font-weight: 800; color: #111827 !important; letter-spacing: -0.03em; margin-bottom: 8px; }
        .hero-empty-p { font-size: 0.96rem; color: #6B7280 !important; max-width: 620px; margin: 0 auto 18px auto; line-height: 1.6; }
        .feat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
        @media (max-width: 900px) { .feat-grid { grid-template-columns: repeat(2, 1fr); } }
        .feat-card {
            background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 14px;
            padding: 20px; text-align: left;
        }
        .feat-num { font-size: 0.72rem; font-weight: 800; color: #2563EB !important; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 6px; }
        .feat-t { font-size: 0.96rem; font-weight: 700; color: #111827 !important; margin-bottom: 6px; }
        .feat-d { font-size: 0.82rem; color: #6B7280 !important; line-height: 1.55; }
        
        /* Subtle Inline (?) Info Tooltip on Stat Cards */
        .tip-wrap {
            position: relative;
            display: inline-flex;
            align-items: center;
            margin-left: 5px;
            cursor: help;
        }
        .tip-dot {
            width: 15px; height: 15px; border-radius: 999px;
            background: #F3F4F6; border: 1px solid #D1D5DB;
            color: #6B7280 !important; font-size: 0.66rem; font-weight: 700;
            display: inline-flex; align-items: center; justify-content: center;
            line-height: 1;
        }
        .tip-wrap:hover .tip-dot {
            background: #EFF6FF; border-color: #93C5FD; color: #1D4ED8 !important;
        }
        .tip-bubble {
            visibility: hidden; opacity: 0;
            position: absolute; bottom: 135%; left: 50%;
            transform: translateX(-50%);
            width: 240px; padding: 9px 11px;
            background: #111827; color: #F9FAFB !important;
            font-size: 0.75rem; font-weight: 400; line-height: 1.45;
            border-radius: 9px; z-index: 999;
            box-shadow: 0 8px 20px rgba(17, 24, 39, 0.22);
            pointer-events: none; transition: opacity 0.14s ease;
            text-align: left; white-space: normal;
        }
        .tip-wrap:hover .tip-bubble {
            visibility: visible; opacity: 1;
        }

        /* Editorial Term Note Cards (Contextual Notes & Guide Tab) */
        .term-grid {
            display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px;
            margin-top: 8px;
        }
        @media (max-width: 820px) { .term-grid { grid-template-columns: 1fr; } }
        .term-card {
            background: #F9FAFB; border: 1px solid #E5E7EB; border-radius: 11px;
            padding: 13px 15px;
        }
        .term-card-white {
            background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 12px;
            padding: 15px 17px; box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03);
        }
        .term-head {
            display: flex; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap;
        }
        .term-name {
            font-size: 0.88rem; font-weight: 700; color: #111827 !important;
        }
        .term-def {
            font-size: 0.82rem; color: #374151 !important; line-height: 1.55; margin-bottom: 6px;
        }
        .term-act {
            font-size: 0.77rem; color: #1D4ED8 !important; background: #EFF6FF;
            border-radius: 7px; padding: 5px 9px; line-height: 1.45;
        }
        .legend-row {
            display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
            margin: 8px 0 4px 0;
        }
        .legend-item {
            display: inline-flex; align-items: center; gap: 7px;
            background: #F9FAFB; border: 1px solid #E5E7EB; border-radius: 9px;
            padding: 7px 12px; font-size: 0.8rem; color: #374151 !important;
        }
        
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color="#374151", size=12),
        showlegend=False,
        margin=dict(l=6, r=36, t=10, b=6),
        hoverlabel=dict(bgcolor="#111827", font_color="#FFFFFF", font_family=FONT_FAMILY),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F3F4F6", zeroline=False, tickfont=dict(color="#6B7280", size=11))
    fig.update_yaxes(showgrid=False, zeroline=False, tickfont=dict(color="#111827", size=12))
    return fig


def render_section(title: str, subtitle: str = "") -> None:
    sub = f'<div class="sec-p">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="sec-h">{html.escape(title)}</div>{sub}', unsafe_allow_html=True)


def render_stat_card(label: str, value: str, pill: str, pill_type: str, note: str, tooltip: str = "") -> None:
    cls = {"rose": "pill-rose", "amber": "pill-amber", "green": "pill-green", "blue": "pill-blue"}.get(pill_type, "pill-slate")
    tip_html = (
        f'<span class="tip-wrap"><span class="tip-dot">?</span><span class="tip-bubble">{html.escape(tooltip)}</span></span>'
        if tooltip
        else ""
    )
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{html.escape(label)}{tip_html}</div>
            <div class="stat-row">
                <span class="stat-num">{html.escape(value)}</span>
                <span class="{cls}">{html.escape(pill)}</span>
            </div>
            <div class="stat-sub">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source_chips(domains_pipe: str, label: str = "Sources cited:") -> str:
    doms = [d.strip() for d in str(domains_pipe).split("|") if d.strip()][:8]
    if not doms:
        return f'<div class="src-strip"><span style="font-size:0.75rem;color:#9CA3AF;">{html.escape(label)} None</span></div>'
    chips = "".join(f'<span class="src-chip">{html.escape(d)}</span>' for d in doms)
    return f'<div class="src-strip"><span style="font-size:0.75rem;font-weight:600;color:#6B7280;">{html.escape(label)}</span>{chips}</div>'


def render_editorial_table(headers: List[str], rows_html: List[List[str]]) -> None:
    """Render a crisp, light-mode editorial HTML table (zero Streamlit dark-canvas bugs!)."""
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows_html:
        tds = "".join(f"<td>{cell}</td>" for cell in row)
        trs.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div class="ed-table-wrap"><table class="ed-table"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def render_term_notes(section_key: str, expander_label: str = "Notes: What do the terms on this page mean?") -> None:
    """Render a clean, collapsible plain-English explainer for the exact terms shown in the current tab."""
    from core.loader import load_json_config

    glossary = load_json_config("glossary.json")
    sec = glossary.get(section_key)
    if not sec or not sec.get("items"):
        return

    st.write("")
    with st.expander(expander_label, expanded=False):
        cards = []
        for item in sec["items"]:
            b_cls = {"rose": "pill-rose", "amber": "pill-amber", "green": "pill-green", "blue": "pill-blue"}.get(item.get("badge", "blue"), "pill-slate")
            cards.append(
                f'<div class="term-card">'
                f'<div class="term-head"><span class="{b_cls}">{html.escape(item["term"])}</span></div>'
                f'<div class="term-def">{html.escape(item["definition"])}</div>'
                f'<div class="term-act"><strong>How to use it:</strong> {html.escape(item["action"])}</div>'
                f'</div>'
            )
        st.markdown(f'<div class="term-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
