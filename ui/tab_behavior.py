"""Tab 3: How AI Answers — Response Archetypes, Format Fingerprint & Defense vs Growth."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st


def render_behavior_tab(filtered_df: pd.DataFrame, own_brand: str) -> pd.DataFrame:
    """Render Response Archetype breakdown, Platform Format Fingerprint, and Branded vs Non-Branded behavior."""
    st.subheader("How AI Answers: Response Types & Platform Behavior")
    st.caption(
        "Explains *how* each LLM structures answers—whether it stays brand-agnostic/educational, "
        "picks a single winner, creates categorized shortlists, hedges with 'depends on baby', or uses tables."
    )

    if filtered_df.empty:
        st.info("No rows match the current sidebar filters.")
        return pd.DataFrame()

    # Top-level behavioral KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Brand-Agnostic (0 Brands)", f"{(filtered_df['num_brands_found'] == 0).mean() * 100:.1f}%")
    c2.metric("Multi-Brand Shortlist / Compare", f"{(filtered_df['num_brands_found'] >= 2).mean() * 100:.1f}%")
    c3.metric("Hedging ('Depends on baby')", f"{filtered_df['has_hedging'].mean() * 100:.1f}%")
    c4.metric("Explicit Closing Verdict", f"{filtered_df['has_verdict'].mean() * 100:.1f}%")
    c5.metric("Avg Answer Length", f"{filtered_df['word_count'].mean():.0f} words")

    # 1. Response Archetype Breakdown
    st.markdown("#### Response Archetypes Breakdown")
    col_ctrl1, col_ctrl2 = st.columns([1, 2])
    with col_ctrl1:
        dim_choice = st.selectbox(
            "Group Response Archetypes by:",
            ["AI Platform", "Topic", "Search Intent", "Branded / Non-Branded", "Date_str"],
            index=0,
            key="behav_dim",
        )
    with col_ctrl2:
        bnb_scope = st.radio(
            "Scope:",
            ["All Filtered", "Non-Branded Only", "Branded Only"],
            horizontal=True,
            index=1,
            key="behav_bnb",
        )

    sub = filtered_df
    if bnb_scope == "Non-Branded Only":
        sub = filtered_df[filtered_df["Branded / Non-Branded"] == "Non-Branded"]
    elif bnb_scope == "Branded Only":
        sub = filtered_df[filtered_df["Branded / Non-Branded"] == "Branded"]

    if sub.empty:
        st.warning("No rows match this scope.")
        return pd.DataFrame()

    arch_ct = (pd.crosstab(sub[dim_choice], sub["response_archetype"], normalize="index") * 100).round(1)
    arch_long = arch_ct.reset_index().melt(id_vars=dim_choice, var_name="Archetype", value_name="Share %")

    fig_arch = px.bar(
        arch_long,
        x="Share %",
        y=dim_choice,
        color="Archetype",
        orientation="h",
        barmode="stack",
        text="Share %",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_arch.update_layout(
        height=max(320, 38 * len(arch_ct)),
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_arch, width="stretch")

    arch_export = arch_ct.reset_index()
    with st.expander("View Response Archetype Percentages Table"):
        st.dataframe(arch_export, width="stretch", hide_index=True)

    st.divider()

    # 2. Platform & Model Format Fingerprint
    st.markdown("#### Format & Style Fingerprint by Platform and Model")
    fp = (
        filtered_df.groupby(["AI Platform", "Model"])
        .agg(
            Rows=("word_count", "size"),
            Avg_Words=("word_count", "mean"),
            Tables_Pct=("has_table", lambda s: s.mean() * 100),
            Bullets_Pct=("has_bullets", lambda s: s.mean() * 100),
            Numbered_Pct=("has_numbered", lambda s: s.mean() * 100),
            Headings_Pct=("has_headings", lambda s: s.mean() * 100),
            Hedging_Pct=("has_hedging", lambda s: s.mean() * 100),
            Verdict_Pct=("has_verdict", lambda s: s.mean() * 100),
            Avg_Brands_Named=("num_brands_found", "mean"),
        )
        .round(1)
        .reset_index()
    )
    st.dataframe(fp, width="stretch", hide_index=True)

    st.divider()

    # 3. Brand Defense vs. Category Growth
    st.markdown(f"#### Strategic Split: Brand Defense (Branded) vs. Category Growth (Non-Branded)")
    col_d, col_g = st.columns(2)
    with col_d:
        st.markdown("**Brand Defense (Branded Prompts)**")
        br_df = filtered_df[filtered_df["Branded / Non-Branded"] == "Branded"]
        if br_df.empty:
            st.info("No Branded prompts in current selection.")
        else:
            caut_rate = (br_df["own_stance"] == "Cautioned / Critiqued").mean() * 100
            comp_hijack = (br_df["num_brands_found"] >= 2).mean() * 100
            st.metric("Cautioned / Critiqued Rate", f"{caut_rate:.1f}%")
            st.metric("Competitor Co-Mentioned in Branded Prompts", f"{comp_hijack:.1f}%")
            st.dataframe(
                br_df["own_stance"].value_counts(normalize=True).mul(100).round(1).rename("Share %").reset_index(),
                width="stretch",
                hide_index=True,
            )

    with col_g:
        st.markdown("**Category Growth (Non-Branded Prompts)**")
        nb_df = filtered_df[filtered_df["Branded / Non-Branded"] == "Non-Branded"]
        if nb_df.empty:
            st.info("No Non-Branded prompts in current selection.")
        else:
            own_pres = nb_df["own_present"].mean() * 100
            agnostic = (nb_df["num_brands_found"] == 0).mean() * 100
            comp_only = ((~nb_df["own_present"]) & (nb_df["num_brands_found"] >= 1)).mean() * 100
            st.metric(f"{own_brand} Presence (Non-Branded)", f"{own_pres:.1f}%")
            st.metric("Competitor Named Without Own Brand", f"{comp_only:.1f}%", help="Immediate displacement gap")
            st.metric("Educational / Brand-Agnostic (0 Brands)", f"{agnostic:.1f}%")

    return arch_export
