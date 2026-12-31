import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

@st.cache_data(ttl=3600)
def load_data():
    try:
        preds = pd.read_csv("data/predictions/upcoming_predictions.csv")
        # We also need the metrics to draw the chart!
        metrics = pd.read_parquet("data/processed/team_metrics.parquet")
        return preds, metrics
    except FileNotFoundError:
        return pd.DataFrame(), pd.DataFrame()


@st.cache_data(ttl=600)
def load_pending_fixtures():
    """Fixtures that exist but have no complete odds set (so aren't predicted)."""
    try:
        return pd.read_parquet("data/processed/fixtures.parquet")
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_latest_form():
    """Current form snapshot (shift(0), includes each team's latest match)."""
    try:
        return pd.read_parquet("data/processed/latest_form.parquet")
    except Exception:
        return pd.DataFrame()


def _fixture_keys(df):
    dates = pd.to_datetime(df['Date'], errors='coerce', utc=True)
    return {
        (date.strftime('%Y-%m-%d %H:%M') if pd.notna(date) else '',
         str(home), str(away))
        for date, home, away in zip(dates, df['HomeTeam'], df['AwayTeam'])
    }


def _render_pending(pending_df):
    if pending_df.empty:
        return

    st.divider()
    st.subheader("Odds pending")
    st.caption(
        f"{len(pending_df)} fixture(s) have no complete odds set, so no prediction "
        "was made. Odds come from football-data.co.uk and The Odds API — set "
        "`ODDS_API_KEY` to enable the latter."
    )

    display = pending_df.copy()
    if 'Date' in display.columns:
        display['Kickoff'] = pd.to_datetime(
            display['Date'], errors='coerce', utc=True
        ).dt.strftime('%Y-%m-%d %H:%M')
        display = display.sort_values('Kickoff')

    cols = [c for c in ['Kickoff', 'Div', 'HomeTeam', 'AwayTeam', 'Source']
            if c in display.columns]
    with st.expander(f"Show {len(display)} fixture(s) awaiting odds", expanded=False):
        st.dataframe(display[cols], hide_index=True, width='stretch')

def create_radar_chart(home_team, away_team, metrics_df, latest_form_df=None):
    """Generates an interactive Head-to-Head Radar Chart with 0-100 Scaling."""

    def latest_row(team, source):
        if source is None or source.empty or 'team' not in source.columns:
            return None
        rows = source[source['team'] == team]
        if rows.empty:
            return None
        if 'Date' in rows.columns:
            rows = rows.sort_values('Date', kind='stable')
        return rows.iloc[-1]

    # Prefer the shift(0) current-form snapshot (the one live predictions use);
    # fall back to the last pre-match row in team_metrics for older data files.
    home_stats = latest_row(home_team, latest_form_df)
    away_stats = latest_row(away_team, latest_form_df)
    if home_stats is None:
        home_stats = latest_row(home_team, metrics_df)
    if away_stats is None:
        away_stats = latest_row(away_team, metrics_df)
    if home_stats is None or away_stats is None:
        missing = home_team if home_stats is None else away_team
        st.warning(f"No rolling form found for {missing} — head-to-head chart unavailable.")
        return go.Figure()

    scale_df = metrics_df if metrics_df is not None and not metrics_df.empty else latest_form_df

    # Define our stats, and explicitly mark which ones are "Bad" (where lower is better)
    stat_configs = [
        {'label': 'Goals', 'key': 'att_goals_scored', 'invert': False},
        {'label': 'Conversion', 'key': 'att_conversion_rate', 'invert': False},
        {'label': 'Conceded', 'key': 'def_goals_conceded', 'invert': True}, # Bad stat
        {'label': 'Pressure', 'key': 'def_pressure_allowed', 'invert': True}, # Bad stat
        {'label': 'Fouls', 'key': 'def_discipline_fouls', 'invert': True} # Bad stat
    ]
    
    categories = [cfg['label'] for cfg in stat_configs]
    
    home_scaled, home_raw = [], []
    away_scaled, away_raw = [], []

    # Calculate the 0-100 Strength Scores dynamically
    try:
        for cfg in stat_configs:
            col_min = scale_df[cfg['key']].min()
            col_max = scale_df[cfg['key']].max()
            
            # Helper to calculate the 0-100 score
            def get_score(val):
                if col_max == col_min: return 50.0
                score = ((val - col_min) / (col_max - col_min)) * 100
                return 100 - score if cfg['invert'] else score

            h_val = home_stats.get(cfg['key'], 0)
            a_val = away_stats.get(cfg['key'], 0)
            h_val = 0 if pd.isna(h_val) else h_val
            a_val = 0 if pd.isna(a_val) else a_val

            # Store the 0-100 score for plotting
            home_scaled.append(get_score(h_val))
            away_scaled.append(get_score(a_val))
            
            # Store the raw number for the hover tooltip (rounded for cleanliness)
            home_raw.append(f"{h_val:.2f}")
            away_raw.append(f"{a_val:.2f}")

    except Exception as e:
        st.error(f"Error mapping columns: {e}")
        return go.Figure()

    # Close the loop for Plotly
    categories.append(categories[0])
    home_scaled.append(home_scaled[0])
    away_scaled.append(away_scaled[0])
    home_raw.append(home_raw[0])
    away_raw.append(away_raw[0])

    fig = go.Figure()

    # Home Team Trace
    fig.add_trace(go.Scatterpolar(
        r=home_scaled,
        theta=categories,
        fill='toself',
        name=home_team,
        line_color='#1f77b4',
        opacity=0.8,
        text=home_raw, # Pass the raw numbers
        hoverinfo="name+theta+text" # Show the raw numbers on hover!
    ))

    # Away Team Trace
    fig.add_trace(go.Scatterpolar(
        r=away_scaled,
        theta=categories,
        fill='toself',
        name=away_team,
        line_color='#d62728',
        opacity=0.7,
        text=away_raw,
        hoverinfo="name+theta+text"
    ))

    # Clean, Normalized Layout
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, 
                range=[0, 100], # The scale is now permanently locked 0-100!
                showticklabels=False, 
                gridcolor="rgba(255,255,255,0.1)" 
            ),
            angularaxis=dict(
                gridcolor="rgba(255,255,255,0.1)",
                tickfont=dict(size=14, color="white") 
            ),
            bgcolor="rgba(0,0,0,0)"
        ),
        showlegend=True,
        title=dict(text=f"Tactical Matchup (Strength Scores 0-100)", font=dict(size=20, color="white")),
        margin=dict(t=80, b=40, l=40, r=40),
        paper_bgcolor="#1E1E1E", 
        font=dict(color="white") 
    )
    
    return fig

def render_predictions():
    st.header("Live Predictions")
    
    preds_df, metrics_df = load_data()
    latest_form_df = load_latest_form()
    if not preds_df.empty and 'Date' in preds_df.columns:
        preds_df = preds_df.sort_values('Date', kind='stable')

    all_fixtures = load_pending_fixtures()
    if not all_fixtures.empty and 'Has_Odds' in all_fixtures.columns:
        pending_df = all_fixtures[~all_fixtures['Has_Odds'].fillna(False)].copy()
        complete_df = all_fixtures[all_fixtures['Has_Odds'].fillna(False)].copy()
    else:
        pending_df = pd.DataFrame()
        complete_df = pd.DataFrame()

    if preds_df.empty:
        st.info("No predictions found. Run `python run_live_predictions.py` to generate them.")
        _render_pending(pending_df)
        return

    # Generated_At marks the last time the prediction set actually changed.
    # Check consistency against the current fixture list rather than treating a
    # quiet, unchanged stretch of days as a pipeline failure.
    if 'Generated_At' in preds_df.columns:
        generated = pd.to_datetime(preds_df['Generated_At'].iloc[0], errors='coerce', utc=True)
        if pd.notna(generated):
            if 'Fixture_Source' in preds_df.columns:
                counts = preds_df['Fixture_Source'].value_counts()
                source = ', '.join(f"{name} {count}" for name, count in counts.items())
            else:
                source = 'unknown'
            st.caption(
                f"Generated {generated:%Y-%m-%d %H:%M} UTC · sources: {source} · "
                f"{len(preds_df)} fixtures"
            )
        else:
            st.warning("These predictions have no usable generation timestamp — they may be stale.")
    else:
        st.warning("These predictions have no generation timestamp — they may be stale.")

    if 'Date' in preds_df.columns:
        kickoffs = pd.to_datetime(preds_df['Date'], errors='coerce', utc=True)
        if kickoffs.notna().any() and kickoffs.min() < pd.Timestamp.now(tz='UTC'):
            st.warning(
                "These predictions include fixture(s) whose kickoff has already passed. "
                "The daily live-prediction run may not have refreshed them — check "
                "`logs/pipeline.log`."
            )
    if not complete_df.empty and _fixture_keys(preds_df) != _fixture_keys(complete_df):
        st.warning(
            "Live predictions are out of step with the current complete-odds fixtures "
            f"({len(preds_df)} predicted vs {len(complete_df)} available). "
            "The daily run may not have finished — check `logs/pipeline.log`."
        )

    for side in ('Home', 'Away'):
        flag = f'{side}_Has_History'
        if flag in preds_df.columns:
            missing = preds_df[~preds_df[flag].fillna(False).astype(bool)]
            if not missing.empty:
                pairs = ', '.join(
                    f"{row['HomeTeam']} vs {row['AwayTeam']}" for _, row in missing.iterrows()
                )
                st.warning(
                    f"Limited history for {side.lower()} team in: {pairs}. "
                    "Those predictions use missing form values rather than zeros."
                )

    # 1. Show the Probability Table
    st.dataframe(
        preds_df[['Date', 'HomeTeam', 'AwayTeam', 'Prob_Home', 'Prob_Draw', 'Prob_Away', 'Expected_Total_Goals']],
        column_config={
            "Prob_Home": st.column_config.ProgressColumn("Home Win %", format="%.2f", min_value=0, max_value=1),
            "Prob_Draw": st.column_config.ProgressColumn("Draw %", format="%.2f", min_value=0, max_value=1),
            "Prob_Away": st.column_config.ProgressColumn("Away Win %", format="%.2f", min_value=0, max_value=1),
            "Expected_Total_Goals": st.column_config.NumberColumn("Exp. Goals", format="%.2f")
        },
        hide_index=True,
        width='stretch'
    )

    st.divider()

    # 2. The Interactive Head-to-Head Radar Chart
    if not metrics_df.empty or not latest_form_df.empty:
        st.subheader("Team Comparison")
        
        # Create a dropdown to select a specific match
        match_options = preds_df.apply(lambda row: f"{row['HomeTeam']} vs {row['AwayTeam']}", axis=1).tolist()
        selected_match = st.selectbox("Select a match to view the tactical matchup:", match_options)
        
        if selected_match:
            # Extract the team names from the dropdown selection
            home_team, away_team = selected_match.split(" vs ")
            
            # Generate and display the Plotly Radar Chart from current form
            radar_fig = create_radar_chart(
                home_team, away_team, metrics_df, latest_form_df=latest_form_df
            )
            st.plotly_chart(radar_fig, width='stretch')

    _render_pending(pending_df)