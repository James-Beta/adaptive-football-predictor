# Football Predictor

Welcome to Football Predictor — a Streamlit app that estimates match outcomes
and expected goals using recent team form and pre-match bookmaker odds.

**Live app:** https://adaptive-football-predictor.streamlit.app

## What you can explore

- **Raw Fixtures** — upcoming matches and whether complete odds are available.
- **Team Form (Metrics)** — each team's current form (including its latest
  completed match) and recent match-by-match rolling numbers.
- **Live Predictions** — win/draw/win probabilities and expected goals for
  matches with complete odds, plus a head-to-head comparison. Matches still
  waiting for odds are listed separately under "Odds pending".
- **Classifier Performance** — how the model has performed this season, with
  weekly accuracy, log loss and goal-error trends and a league breakdown.

## How it works

1. The app gathers recent results, team form and current pre-match odds.
2. It combines each team's attacking and defensive form with the odds to
   estimate outcomes and goals. Only information available before kick-off
   is used — post-match statistics are never model inputs.
3. As new results arrive, the model updates week by week. The performance
   page tracks those genuine before-the-match predictions.

Odds are never guessed: if a fixture lacks a complete 1X2 and totals market,
it is shown as pending rather than fed zero-filled values to the model.

## Coverage

Live fixtures focus on Europe's top five leagues (Premier League, La Liga,
Bundesliga, Serie A, Ligue 1), plus any other fixtures supplied with complete
odds by the football-data.co.uk feed. Historical training and the 2026/27
performance page cover the wider set of divisions in that feed (22 divisions
this season).

## Tech stack

Python · pandas · LightGBM · scikit-learn · Streamlit · Plotly

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Good to know

- Predictions are only made where complete pre-match odds are available.
- Predictions are statistical estimates, not betting advice.
