"""Lightweight executive CSS styling and reusable plain-English UI helpers."""
from __future__ import annotations

from typing import List
import streamlit as st


def inject_executive_css() -> None:
    st.markdown(
        """
        <style>
        .takeaway-box {
            background: #F0F7FF;
            border-left: 5px solid #0066CC;
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 18px;
        }
        .takeaway-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #003A70;
            margin-bottom: 8px;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E4E7EC;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.84rem;
            color: #475467;
            font-weight: 600;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.9rem;
            font-weight: 700;
            color: #101828;
            line-height: 1.15;
            margin-bottom: 6px;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #667085;
            margin-top: 6px;
        }
        .badge-green {
            display: inline-block;
            background: #D1FADF;
            color: #027A48;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
        }
        .badge-amber {
            display: inline-block;
            background: #FEF0C7;
            color: #B54708;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
        }
        .badge-red {
            display: inline-block;
            background: #FEE4E2;
            color: #B42318;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
        }
        .badge-blue {
            display: inline-block;
            background: #E0F2FE;
            color: #026AA2;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
            margin-bottom: 6px;
        }
        .surprise-card {
            background: #FFFFFF;
            border: 1px solid #EAECF0;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05);
        }
        .surprise-title {
            font-size: 1.0rem;
            font-weight: 700;
            color: #101828;
            margin: 4px 0 8px 0;
        }
        .surprise-body {
            font-size: 0.9rem;
            color: #344054;
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_takeaway_box(title: str, bullets: List[str]) -> None:
    md_bullets = "\n".join(f"- {b}" for b in bullets)
    st.markdown(
        f'<div class="takeaway-box"><div class="takeaway-title">{title}</div></div>',
        unsafe_allow_html=True,
    )
    # Render markdown bullets cleanly directly inside a styled container
    with st.container(border=True):
        st.markdown(md_bullets)


def render_kpi_card(label: str, value_str: str, status_label: str, color_key: str, subtitle: str) -> None:
    badge_cls = {
        "green": "badge-green",
        "amber": "badge-amber",
        "red": "badge-red",
    }.get(color_key, "badge-blue")
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value_str}</div>
            <span class="{badge_cls}">{status_label}</span>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
