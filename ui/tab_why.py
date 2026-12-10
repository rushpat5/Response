"""Tab 2: Why It's Happening — How AI Frames Us, Strengths vs. Friction, Sources & Real Quotes."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from core.narrative import highlight_response_html
from core.storytelling import build_why_story


def render_why_tab(
    filtered_df: pd.DataFrame,
    brand_config: Dict[str, Any],
    mat_df: pd.DataFrame,
    citations_res: Dict[str, Any],
    language: str,
) -> None:
    """Render plain-English breakdown of HOW and WHY AI talks about our brand."""
    own_brand = brand_config["own_brand"]
    if filtered_df.empty:
        st.info("No answers match the current filters.")
        return

    pres = filtered_df[filtered_df["own_present"]]
    if pres.empty:
        st.warning(f"{own_brand} does not appear in any answers for this filter selection.")
        return

    # 1. Plain-English Takeaway Box
    bullets = build_why_story(filtered_df, own_brand, mat_df, citations_res)
    with st.container(border=True):
        st.markdown(f"#### Why AI Presents {own_brand} This Way")
        for b in bullets:
            st.markdown(f"- {b}")

    st.write("")

    # 2. Tone Split + Top Themes AI Associates With Us
    col_l, col_r = st.columns([1, 1.35])
    with col_l:
        st.markdown(f"#### How AI Describes {own_brand}")
        stance_counts = pres["own_stance"].value_counts().reset_index()
        stance_counts.columns = ["Tone", "Answers"]
        fig_donut = px.pie(
            stance_counts,
            names="Tone",
            values="Answers",
            hole=0.52,
            color="Tone",
            color_discrete_map={
                "Strongly Recommended": "#12B76A",
                "Recommended (With a 'But...')": "#2E90FA",
                "Neutral Mention": "#98A2B3",
                "Cautious / Concerns Raised": "#F04438",
            },
        )
        fig_donut.update_layout(
            height=330,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_donut, width="stretch")

    with col_r:
        st.markdown(f"#### What AI Talks About Most With {own_brand}")
        if not mat_df.empty and own_brand in mat_df["Brand"].values:
            tcols = [c for c in mat_df.columns if c not in ("Brand", "Type", "Mentions Analyzed")]
            own_row = mat_df[mat_df["Brand"] == own_brand].iloc[0]
            theme_df = pd.DataFrame([{"Theme": t, "% of Our Mentions": float(own_row[t])} for t in tcols])
            theme_df = theme_df[theme_df["% of Our Mentions"] > 0].sort_values("% of Our Mentions", ascending=False)
            if not theme_df.empty:
                fig_th = px.bar(
                    theme_df.head(8),
                    x="% of Our Mentions",
                    y="Theme",
                    orientation="h",
                    text="% of Our Mentions",
                    color="Theme",
                    color_discrete_map={
                        "Ingredient & Safety Concerns": "#F04438",
                        "Higher Price / Premium": "#F79009",
                    },
                )
                fig_th.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
                fig_th.update_layout(
                    height=330,
                    showlegend=False,
                    xaxis=dict(title="% of Brand Sentences Mentioning This Topic"),
                    yaxis=dict(title="", autorange="reversed"),
                    margin=dict(l=10, r=25, t=10, b=10),
                )
                st.plotly_chart(fig_th, width="stretch")
        else:
            st.info("Not enough brand sentences to extract themes in this slice.")

    st.divider()

    # 3. Which Websites Shape AI's Opinion
    st.markdown("#### Which Websites Shape What AI Says?")
    if citations_res.get("total_citations", 0) == 0:
        st.info("No cited website links were found in this selection.")
    else:
        cs1, cs2 = st.columns(2)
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
                st.success("No recurring external websites linked to brand concerns in this slice.")
            else:
                st.dataframe(
                    caut_df[["Domain", "Citations_In_Cautioned_Rows", "Top_Topic"]].head(10).rename(
                        columns={"Citations_In_Cautioned_Rows": "Concern Answers", "Top_Topic": "Main Topic"}
                    ),
                    width="stretch",
                    hide_index=True,
                )

    st.divider()

    # 4. Read Real AI Answers (Clean & Traceable)
    st.markdown(f"#### Read Real AI Answers About {own_brand}")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        tone_pick = st.selectbox(
            "Show answers where AI is:",
            ["All Mentions"] + sorted(pres["own_stance"].unique().tolist()),
            key="why_tone",
        )
    with col_f2:
        topic_pick = st.selectbox(
            "Filter by topic:",
            ["All Topics"] + sorted(pres["Topic"].unique().tolist()),
            key="why_topic",
        )

    sub_q = pres.copy()
    if tone_pick != "All Mentions":
        sub_q = sub_q[sub_q["own_stance"] == tone_pick]
    if topic_pick != "All Topics":
        sub_q = sub_q[sub_q["Topic"] == topic_pick]
    sub_q = sub_q.reset_index(drop=True)

    if sub_q.empty:
        st.info("No matching answers for that tone and topic.")
    else:
        labels = [
            f"[{r['AI Platform']} • {r['own_stance']}] {r['Prompt (English)'][:100]}"
            for _, r in sub_q.head(100).iterrows()
        ]
        sel_i = st.selectbox("Pick a question to read AI's full answer:", range(len(labels)), format_func=lambda i: labels[i], key="why_pick")
        rec = sub_q.iloc[sel_i]
        st.markdown(f"**Question asked:** {rec['Prompt (English)']}")
        st.caption(
            f"Platform: **{rec['AI Platform']}** • Topic: **{rec['Topic']}** • Date: **{rec['Date_str']}**  |  "
            "Highlights: Green = Our Brand • Amber = Competitor • Blue underline = Recommendation • Red underline = Caution / 'But...'"
        )
        st.markdown(highlight_response_html(rec["clean_body"], brand_config, language), unsafe_allow_html=True)
