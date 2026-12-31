import streamlit as st
import pandas as pd

@st.cache_data(ttl=3600)
def load_team_metrics():
    try:
        return pd.read_parquet("data/processed/team_metrics.parquet")
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=3600)
def load_latest_form():
    try:
        return pd.read_parquet("data/processed/latest_form.parquet")
    except Exception:
        return pd.DataFrame()

def render_team_stats():
    st.header("📊 Team Form & Rolling Metrics")

    df = load_team_metrics()
    latest = load_latest_form()

    if df.empty and latest.empty:
        st.info("No metrics found. Run the data pipeline first.")
        return

    teams = set()
    if 'team' in df.columns:
        teams.update(df['team'].dropna().astype(str))
    if 'team' in latest.columns:
        teams.update(latest['team'].dropna().astype(str))
    if not teams:
        st.dataframe(df.tail(100), hide_index=True, width='stretch')
        return

    selected_team = st.selectbox("Search for a Team:", sorted(teams))

    # Current form is the shift(0) snapshot that live predictions use: it
    # includes each team's most recent completed match.
    if not latest.empty and 'team' in latest.columns:
        current = latest[latest['team'].astype(str) == selected_team].copy()
        if not current.empty:
            st.subheader("Current form")
            st.caption(
                "Trailing five-match rolling averages including each team's most "
                "recent completed match — the same snapshot live predictions use."
            )
            display_cols = [c for c in current.columns if c not in ('Date', 'opponent')]
            st.dataframe(current[display_cols], hide_index=True, width='stretch')
            if 'Date' in current.columns:
                st.caption(f"Latest completed match: {current['Date'].iloc[0]}")

    if not df.empty and 'team' in df.columns:
        team_df = df[df['team'].astype(str) == selected_team].copy()
        if 'Date' in team_df.columns:
            team_df = team_df.sort_values('Date', ascending=False, kind='stable')
        st.subheader("Recent match-by-match form")
        st.caption("Pre-match rolling values before each of the team's last 10 completed matches.")
        st.dataframe(team_df.head(10), hide_index=True, width='stretch')
