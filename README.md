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
- **Classifier Performance** — out-of-sample accuracy, log loss and goal error
  broken down by season, matchweek and league.

## How it works

1. Historical results are collected from football-data.co.uk for the last
   several seasons.
2. Rolling team-form features are calculated for each match. Betting odds are
   converted to implied probabilities and used as model features.
3. Three independent random-forest classifiers predict home win, draw and away
   win. Two regressors estimate home and away goals.
4. The model is retrained from scratch as new results arrive, validated on a
   chronological holdout, then refit on all available history.
5. Upcoming fixtures from football-data.co.uk, OpenFootball and The Odds API
   are merged, cleaned and scored.

Odds are never guessed: if a fixture lacks a complete 1X2 and totals market,
it is shown as pending rather than fed zero-filled values to the model.

## Tech stack

Python · pandas · scikit-learn · Streamlit · Plotly

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Notes

- Coverage is limited to the top five European leagues and to fixtures where
  bookmaker odds are available.
- Predictions are statistical estimates, not betting advice.
