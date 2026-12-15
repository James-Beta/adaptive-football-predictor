import json

import streamlit as st
import pandas as pd

@st.cache_data(ttl=3600)
def load_fixtures():
    try:
        return pd.read_parquet("data/processed/fixtures.parquet")
    except FileNotFoundError:
        return pd.DataFrame()

@st.cache_data(ttl=600)
def load_fixtures_meta():
    try:
        with open("data/processed/fixtures_meta.json", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}

def render_fixtures():
    st.header("📅 Raw Upcoming Fixtures")
    
    df = load_fixtures()
    
    if df.empty:
        st.info("No fixtures found. Run the data pipeline first.")
        return
        
    meta = load_fixtures_meta()
    if meta.get('generated_at'):
        fetched = pd.to_datetime(meta['generated_at'], errors='coerce', utc=True)
        stamp = fetched.strftime('%Y-%m-%d %H:%M UTC') if pd.notna(fetched) else meta['generated_at']
        with_odds = meta.get('with_odds')
        odds_note = f" · {with_odds} with complete odds" if with_odds is not None else ""
        summary = f"{meta.get('row_count', len(df))} fixtures{odds_note}"

        if pd.notna(fetched):
            age_hours = (pd.Timestamp.now(tz='UTC') - fetched).total_seconds() / 3600
            if age_hours >= 30:
                # The scheduled run refreshes this every morning, so a much
                # older stamp means it failed. Before, that failure was
                # completely invisible in the app.
                st.warning(
                    f"Fixture data is {age_hours / 24:.1f} days old (last successful "
                    f"fetch {stamp}). The daily pipeline may have failed — check "
                    f"`logs/pipeline.log`."
                )
            else:
                st.caption(f"Last successful fixture fetch: {stamp} · {summary}")
        else:
            st.caption(f"Last successful fixture fetch: {stamp} · {summary}")

    # A freshly built file starts at the next kickoff (the pipeline trims from
    # the local start of day), so a kickoff before today means it is stale.
    if 'Date' in df.columns:
        kickoffs = pd.to_datetime(df['Date'], errors='coerce', utc=True).dt.tz_convert(None)
        if kickoffs.notna().any() and kickoffs.min() < pd.Timestamp.now().normalize():
            st.warning(
                f"This fixture file still starts at {kickoffs.min():%Y-%m-%d %H:%M} UTC "
                "(before today) — it has not been refreshed since, so it may include "
                "already-played matches."
            )

    st.dataframe(df, hide_index=True, width='stretch')