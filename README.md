# Football Predictor

A Streamlit app that predicts the outcome of upcoming football matches in
Europe's top five leagues (England, Spain, Germany, Italy and France) from
recent team form and pre-match betting odds.

**Live app:** https://adaptive-football-predictor.streamlit.app

## What it does

The app has four views:

- **Raw Fixtures** — upcoming matches from several schedule sources, with the
  latest results and whether a complete set of odds is available.
- **Team Form (Metrics)** — rolling five-match attacking and defensive stats
  for every team.
- **Live Predictions** — win/draw/win probabilities and expected goals for
  fixtures with complete odds, plus a head-to-head radar chart comparing the
  two teams. Fixtures missing any odds are listed separately under
  "Odds pending" instead of being predicted.
- **Classifier Performance** — genuine 2026/27 weekly walk-forward accuracy,
  log loss and goal error, with cumulative and rolling trends by league.

## How it works

1. Historical results are collected from football-data.co.uk for the last
   several seasons.
2. Only pre-match information is used as model input: trailing rolling team
   form and betting odds converted to implied probabilities. Post-match
   statistics such as shots and cards are never model features.
3. A multiclass LightGBM classifier predicts home win, draw and away win
   probabilities, blended with the pre-match market odds. Two LightGBM
   regressors estimate home and away goals.
4. The 2026/27 season is simulated week by week: the model starts from
   pre-season training only, predicts each week before results are known, then
   updates incrementally with recency-weighted replay or periodically rebuilds
   from recent history. The same state drives live predictions.
5. Upcoming fixtures from football-data.co.uk, OpenFootball and The Odds API
   are merged, cleaned and scored.

Odds are never guessed: if a fixture lacks a complete 1X2 and totals market,
it is shown as pending rather than fed zero-filled values to the model.

## Tech stack

Python · pandas · LightGBM · scikit-learn · Streamlit · Plotly

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Notes

- Coverage is limited to the top five European leagues and to fixtures where
  bookmaker odds are available.
- Predictions are statistical estimates, not betting advice.
