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

def create_radar_chart(home_team, away_team, metrics_df):
    """Generates an interactive Head-to-Head Radar Chart with 0-100 Scaling"""

    def latest_row(team):
        rows = metrics_df[metrics_df['team'] == team]
        if rows.empty:
            return None
        if 'Date' in rows.columns:
            rows = rows.sort_values('Date')
        return rows.iloc[-1]

    home_stats = latest_row(home_team)
    away_stats = latest_row(away_team)
    if home_stats is None or away_stats is None:
        missing = home_team if home_stats is None else away_team
        st.warning(f"No rolling form found for {missing} — head-to-head chart unavailable.")
        return go.Figure()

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
            col_min = metrics_df[cfg['key']].min()
            col_max = metrics_df[cfg['key']].max()
            
            # Helper to calculate the 0-100 score
            def get_score(val):
                if col_max == col_min: return 50.0
                score = ((val - col_min) / (col_max - col_min)) * 100
                return 100 - score if cfg['invert'] else score

            h_val = home_stats.get(cfg['key'], 0)
            a_val = away_stats.get(cfg['key'], 0)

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

    # Plotly requires the loop to be "closed" by repeating the first value at the end
    categories.append(categories[0])
    home_values.append(home_values[0])
    away_values.append(away_values[0])

    fig = go.Figure()

    # Add Home Team Polygon (Blue)
    fig.add_trace(go.Scatterpolar(
        r=home_values,
        theta=categories,
        fill='toself',
        name=home_team,
        line_color='#1f77b4',
        opacity=0.8
    ))

    # Add Away Team Polygon (Red)
    fig.add_trace(go.Scatterpolar(
        r=away_values,
        theta=categories,
        fill='toself',
        name=away_team,
        line_color='#d62728',
        opacity=0.7
    ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, max(max(home_values), max(away_values)) * 1.2])),
        showlegend=True,
        title=dict(text=f"Tactical Matchup: {home_team} vs {away_team}", font=dict(size=20)),
        margin=dict(t=80, b=40, l=40, r=40)
    )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, 
                range=[0, max(max(home_values), max(away_values)) * 1.2],
                showticklabels=False, # Hides the messy numbers on the web
                gridcolor="rgba(0,0,0,0.1)" # Faint spiderweb lines
            ),
            angularaxis=dict(
                gridcolor="rgba(0,0,0,0.1)",
                tickfont=dict(size=14, color="white") # Makes your simple words pop!
            ),
            bgcolor="rgba(0,0,0,0)" # Transparent background
        ),
        showlegend=True,
        title=dict(text=f"Tactical Matchup: {home_team} vs {away_team}", font=dict(size=20)),
        margin=dict(t=80, b=40, l=40, r=40),
        paper_bgcolor="#1E1E1E" # Dark mode background like professional analytics
    )
    
    return fig

def render_predictions():
    st.header(" This Weekend's Predictions")
    
    preds_df, metrics_df = load_data()
    if not preds_df.empty and 'Date' in preds_df.columns:
        preds_df = preds_df.sort_values('Date')

    pending_df = load_pending_fixtures()
    if not pending_df.empty and 'Has_Odds' in pending_df.columns:
        pending_df = pending_df[~pending_df['Has_Odds'].fillna(False)].copy()
    else:
        pending_df = pd.DataFrame()

    if preds_df.empty:
        st.info("No predictions found. Run `python run_live_predictions.py` to generate them.")
        _render_pending(pending_df)
        return

    # Tell the user how fresh this is — a silent two-week-old table is how the
    # previous fixtures outage went unnoticed.
    if 'Generated_At' in preds_df.columns:
        generated = pd.to_datetime(preds_df['Generated_At'].iloc[0], errors='coerce', utc=True)
        if pd.notna(generated):
            age_hours = (pd.Timestamp.now(tz='UTC') - generated).total_seconds() / 3600
            if 'Fixture_Source' in preds_df.columns:
                counts = preds_df['Fixture_Source'].value_counts()
                source = ', '.join(f"{name} {count}" for name, count in counts.items())
            else:
                source = 'unknown'
            if age_hours >= 30:
                st.warning(
                    f"⚠ Predictions were generated {age_hours / 24:.1f} days ago "
                    f"({generated:%Y-%m-%d %H:%M} UTC, sources: {source}). "
                    "They may not reflect the latest fixtures or form — check "
                    "`logs/pipeline.log` if the daily run did not update them."
                )
            else:
                st.caption(
                    f"Generated {generated:%Y-%m-%d %H:%M} UTC · sources: {source} · "
                    f"{len(preds_df)} fixtures"
                )
    else:
        st.warning("These predictions have no generation timestamp — they may be stale.")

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
    if not metrics_df.empty:
        st.subheader("Team Comparison")
        
        # Create a dropdown to select a specific match
        match_options = preds_df.apply(lambda row: f"{row['HomeTeam']} vs {row['AwayTeam']}", axis=1).tolist()
        selected_match = st.selectbox("Select a match to view the tactical matchup:", match_options)
        
        if selected_match:
            # Extract the team names from the dropdown selection
            home_team, away_team = selected_match.split(" vs ")
            
            # Generate and display the Plotly Radar Chart
            radar_fig = create_radar_chart(home_team, away_team, metrics_df)
            st.plotly_chart(radar_fig, width='stretch')

    _render_pending(pending_df)