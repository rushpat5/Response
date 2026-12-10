# Nexus GEO Narrative & LLM Behavior Analyzer

A 100% free, region-agnostic Streamlit application for analyzing Nexus raw AI response exports across **UK, ES, FR, DE, PL, and RO**.

## Key Capabilities
1. **Pre-Flight Coverage & Data Health Audit:** Catches literal `"No Response"` failures, technical error strings, duplicate prompts, near-duplicate Topic typos, prompt-set churn across runs, and underlying LLM model upgrades *before* calculating any KPI.
2. **Free-Flow Brand Discovery (Zero Hardcoded Competitor Lists):** Automatically scans whichever regional export you upload to surface brands mentioned by AI, merges case/accent/sub-line variants, and lets you verify or adjust brands in a 10-second interactive table (with Save/Load JSON support).
3. **What AI Says (Brand vs. Competitor Framing):** Strips `---References---` footers and inline URLs first, then maps brand-mentioning sentences across 10 multilingual baby-care pillars (*Absorption & Leaks, Softness/Fit, Sensitive Skin, Eco/Clean Ingredients, Value, Premium Price, Safety Caution, Endorsement, Overnight, Sustainability*), side-by-side Brand Persona comparisons, TF-IDF distinctive phrases, and product sub-line tracking.
4. **How AI Answers (Response Archetypes & Platform Behavior):** Classifies every row into 6 behavioral archetypes (*Brand-Agnostic Educational, Own-Brand Exclusive, Single Competitor Pick, Ranked Shortlist, Hedged Comparison, General Multi-Brand*) plus word count, tables, headings, hedging, and verdict rates.
5. **How LLMs Change (Run A vs. Run B L4L Drift):** Strict Like-for-Like comparison on overlapping prompts, Model Switch alerts, and a **Side-by-Side Before vs. After Prompt Diff Viewer** with color-coded highlights.
6. **Scorecard, Co-Mentions, Citations & QBR Excel Pack:** Nexus RAG KPI Scorecard, Competitor Co-Mention & Before/After matrix, B.com vs. Sister Brand vs. 3PP Citation Intelligence (with Narrative-to-Source Caution Linker), and a 1-click multi-sheet QBR `.xlsx` export.

## Deploy to GitHub + Streamlit Community Cloud (Free)
1. Unzip this folder and push all files to a GitHub repository (private repos work on Streamlit Community Cloud's free tier for 1 private app).
2. Go to [share.streamlit.io](https://share.streamlit.io/), click **Create app**, select your GitHub repo, set **Main file path** to `app.py`, and click **Deploy**.
3. Under **Advanced settings**, choose Python `3.12`.
4. No API keys or secrets are required to run the full tool.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
