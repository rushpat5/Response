"""Tab 2: Why It's Happening — Brand Tone, Top Themes, Shaping Websites & Real Highlighted Quotes."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from core.narrative import highlight_response_html
from core.storytelling import build_why_story
from ui.charts import style_figure
from ui.styles import PLOTLY_CONFIG, render_brief_card, render_section_header


def render_why_tab(
    filtered_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    mat_df: pd.DataFrame,
    citations_res: Dict[str, Any],
    language: str,
) -> None:
    own_brand = brand_config["own_brand"]
    if filtered_df.empty:
        st.info("No answers match the current filters.")
        return

    pres = filtered_df[filtered_df["own_present"]]
    if pres.empty:
        st.warning(f"{own_brand} does not appear in any answers for this filter selection.")
        return

    bullets = build_why_story(filtered_df, own_brand, mat_df, citations_res)
    render_brief_card(f"Why AI Presents {own_brand} This Way", bullets)

    col_l, col_r = st.columns([1, 1.35], gap="medium")
    with col_l:
        with st.container(border=True):
            render_section_header(f"How AI Describes {own_brand}", "Tone across answers where our brand appears")
            stance_counts = pres["own_stance"].value_counts().reset_index()
            stance_counts.columns = ["Tone", "Answers"]
            fig_d = px.pie(
                stance_counts,
                names="Tone",
                values="Answers",
                hole=0.58,
                color="Tone",
                color_discrete_map={
                    "Strongly Recommended": "#10B981",
                    "Recommended (With a 'But...')": "#2563EB",
                    "Neutral Mention": "#CBD5E1",
                    "Cautious / Concerns Raised": "#F43F5E",
                },
            )
            fig_d.update_traces(textposition="inside", textinfo="percent", marker=dict(line=dict(color="#FFFFFF", width=2)))
            fig_d = style_figure(fig_d, height=320, show_legend=True)
            fig_d.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5, font=dict(size=11)))
            st.plotly_chart(fig_d, width="stretch", config=PLOTLY_CONFIG)

    with col_r:
        with st.container(border=True):
            render_section_header(f"What AI Talks About Most With {own_brand}", "% of our brand sentences mentioning each topic")
            if not mat_df.empty and own_brand in mat_df["Brand"].values:
                tcols = [c for c in mat_df.columns if c not in ("Brand", "Type", "Mentions Analyzed")]
                own_row = mat_df[mat_df["Brand"] == own_brand].iloc[0]
                tdf = pd.DataFrame([{"Theme": t, "Share": float(own_row[t])} for t in tcols])
                tdf = tdf[tdf["Share"] > 0].sort_values("Share", ascending=False).head(8)
                if not tdf.empty:
                    colors = [
                        "#F43F5E" if t == "Ingredient & Safety Concerns"
                        else ("#F59E0B" if t == "Higher Price / Premium" else "#2563EB")
                        for t in tdf["Theme"]
                    ]
                    fig_t = px.bar(tdf, x="Share", y="Theme", orientation="h", text="Share")
                    fig_t.update_traces(marker_color=colors, texttemplate="%{text:.0f}%", textposition="outside", width=0.58)
                    fig_t = style_figure(fig_t, height=320)
                    fig_t.update_xaxes(range=[0, max(tdf["Share"].max() * 1.25, 25)], title="")
                    fig_t.update_yaxes(title="", autorange="reversed")
                    st.plotly_chart(fig_t, width="stretch", config=PLOTLY_CONFIG)
            else:
                st.info("Not enough brand sentences in this selection to extract themes.")

    st.write("")

    # Websites shaping AI's opinion
    with st.container(border=True):
        render_section_header("Which Websites Shape What AI Says?", "AI pulls its facts and opinions from these top cited sources")
        if citations_res.get("total_citations", 0) == 0:
            st.info("No cited website links were found in this selection.")
        else:
            cs1, cs2 = st.columns(2, gap="medium")
            with cs1:
                st.markdown("**Top Websites AI Relies On Overall**")
                dom_show = citations_res["domain_summary"][["Domain", "Bucket", "Citations", "Top_Topic"]].head(10).rename(
                    columns={"Bucket": "Website Type", "Top_Topic": "Main Topic"}
                )
                st.dataframe(dom_show, width="stretch", hide_index=True)
            with cs2:
                st.markdown(f"**External Sites Cited When AI Raises Concerns About {own_brand}**")
                caut_df = citations_res.get("caution_sources", pd.DataFrame())
                if caut_df.empty:
                    st.success(f"Very few concerns raised about {own_brand} in this slice — no recurring negative 3rd-party sources.")
                else:
                    st.dataframe(
                        caut_df[["Domain", "Citations_In_Cautioned_Rows", "Top_Topic"]].head(10).rename(
                            columns={"Citations_In_Cautioned_Rows": "Concern Answers", "Top_Topic": "Main Topic"}
                        ),
                        width="stretch",
                        hide_index=True,
                    )

    st.write("")

    # Real Highlighted AI Answers
    with st.container(border=True):
        render_section_header(f"Read Real AI Answers About {own_brand}", "Every number above links directly back to actual AI answers")
        cf1, cf2 = st.columns(2)
        with cf1:
            tone_pick = st.selectbox("Filter by AI tone:", ["All Mentions"] + sorted(pres["own_stance"].unique().tolist()), key="why_tone")
        with cf2:
            topic_pick = st.selectbox("Filter by topic:", ["All Topics"] + sorted(pres["Topic"].unique().tolist()), key="why_topic")

        sub_q = pres.copy()
        if tone_pick != "All Mentions":
            sub_q = sub_q[sub_q["own_stance"] == tone_pick]
        if topic_pick != "All Topics":
            sub_q = sub_q[sub_q["Topic"] == topic_pick]
        sub_q = sub_q.reset_index(drop=True)

        if sub_q.empty:
            st.info("No matching answers for that tone and topic.")
        else:
            labels = [f"[{r['AI Platform']} • {r['own_stance']}] {r['Prompt (English)'][:100]}" for _, r in sub_q.head(100).iterrows()]
            sel_i = st.selectbox("Select a question to inspect:", range(len(labels)), format_func=lambda i: labels[i], key="why_pick")
            rec = sub_q.iloc[sel_i]
            st.markdown(f"**Question:** {rec['Prompt (English)']}")
            st.caption(
                f"Platform: **{rec['AI Platform']}** • Topic: **{rec['Topic']}** • Date: **{rec['Date_str']}**  |  "
                "Green = Our Brand • Amber = Competitor • Blue underline = Recommendation • Red underline = Caveat"
            )
            st.markdown(highlight_response_html(rec["clean_body"], brand_config, language), unsafe_allow_html=True)
