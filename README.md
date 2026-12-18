# Advanced Hockey Analytics: NHL Expected Goals (xG) & Goals Above Expected (GAE) Pipeline

An end-to-end, leak-free machine learning pipeline that transforms raw multi-season NHL play-by-play shot logs (2021–2026) into calibrated **Expected Goals (xG)** probabilities and player-level **Goals Above Expected (GAE)** rankings.

* **Live Interactive Dashboard:** `[Add Streamlit Community Cloud URL after deploying app.py]`
* **Auto-Updated 2026 Skater Leaderboard:** [`data/processed/player_gae_rankings.csv`](data/processed/player_gae_rankings.csv)

---

## Overview & Motivation

Raw goal totals and shooting percentages conflate sustainable finishing skill with high shot volume and short-term variance. This pipeline isolates individual finishing talent from shot quality across **640,795 unblocked NHL shot attempts**:

1. **Predicts Shot-Level xG:** Estimates the true probability ($0\%$–$100\%$) that each unblocked shot becomes a goal based strictly on physical geometry, shot mechanics, and game state—never player identity or pre-computed public predictions.
2. **Evaluates Player Finishing (GAE):** Aggregates out-of-sample 2026 test predictions by skater (`shooterPlayerId`) to compute $\text{GAE} = \text{Actual Goals} - \sum \text{xG}$, separating elite finishers from high-volume perimeter shooters.
3. **Automates Daily Updates:** Uses a scheduled GitHub Actions workflow (`daily_xg_pipeline.yml`) to fetch nightly NHL shot logs, run inference with the frozen champion model, and refresh the leaderboard automatically.

---

## Pipeline Architecture

```text
[MoneyPuck Nightly Shot Logs (shots_*.csv)]
                    │
                    ▼
1. src/fetch_data.py    ──► Pulls latest 2026 shot archive into data/raw/
                    │
                    ▼
2. src/ingest.py        ──► Filters unblocked shots (GOAL, SHOT, MISS), enforces strict column
                    │       allowlist (zero xGoal leakage), mirrors coordinates to +89 ft net
                    ▼
3. src/features.py      ──► Engineers Euclidean distance, shot angle, slot/goal-line flags,
                    │       shooter-perspective manpower/score states, and implied puck speed
                    ▼
4. src/train.py         ──► Expanding-window season CV (2021–2025) across 4 candidate models;
   src/predict_daily.py     promotes lowest Log-Loss model & scores untouched 2026 holdout shots
                    │
                    ▼
5. src/evaluate_gae.py   ──► Aggregates GAE, GAE/100 shots, and Goals/xG ratio per skater;
                    │       exports data/processed/player_gae_rankings.csv
                    ▼
6. app.py               ──► Interactive Streamlit + Plotly dashboard (Leaderboard, Quadrant, Rink Map)