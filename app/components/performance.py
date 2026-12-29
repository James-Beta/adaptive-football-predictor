import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DIVISION_NAMES = {
    "E0": "Premier League",
    "E1": "Championship",
    "E2": "League One",
    "E3": "League Two",
    "EC": "National League",
    "SP1": "La Liga",
    "SP2": "Segunda División",
    "I1": "Serie A",
    "I2": "Serie B",
    "D1": "Bundesliga",
    "D2": "2. Bundesliga",
    "F1": "Ligue 1",
    "F2": "Ligue 2",
    "N1": "Eredivisie",
    "B1": "Belgian Pro League",
    "P1": "Primeira Liga",
    "T1": "Süper Lig",
    "G1": "Super League Greece",
    "SC0": "Scottish Premiership",
    "SC1": "Scottish Championship",
    "SC2": "Scottish League One",
    "SC3": "Scottish League Two",
}

REQUIRED_COLUMNS = {
    "Season", "Matchweek", "Date", "Div", "HomeTeam", "AwayTeam",
    "FTR", "Predicted_Result", "Correct", "Prob_Home", "Prob_Draw", "Prob_Away",
}


def _division_label(code: str) -> str:
    return DIVISION_NAMES.get(code, code)


@st.cache_data(ttl=300)
def load_performance_history():
    try:
        return pd.read_csv("logs/season_predictions.csv")
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def load_performance_meta():
    try:
        with open("logs/season_predictions_meta.json", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _prepare_history(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out["Matchweek"] = pd.to_numeric(out["Matchweek"], errors="coerce")
    out = out.dropna(subset=["Date", "Matchweek"]).copy()
    out["Matchweek"] = out["Matchweek"].astype(int)
    out["Season"] = out["Season"].astype(str)
    out["Div"] = out["Div"].fillna("").astype(str)

    if out["Correct"].dtype != bool:
        out["Correct"] = out["Correct"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})

    for col in ["Log_Loss", "Goal_Error", "FTHG", "FTAG",
                "Prob_Home", "Prob_Draw", "Prob_Away", "Expected_Total_Goals"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Fallbacks in case an older history file lacks the derived columns.
    if "Log_Loss" not in out.columns:
        label_idx = out["FTR"].map({"H": 0, "D": 1, "A": 2}).fillna(0).astype(int).to_numpy()
        probs = out[["Prob_Home", "Prob_Draw", "Prob_Away"]].to_numpy(dtype=float)
        actual_prob = probs[np.arange(len(out)), label_idx]
        out["Log_Loss"] = -np.log(np.clip(actual_prob, 1e-15, 1.0))
    if "Goal_Error" not in out.columns and {"Expected_Total_Goals", "FTHG", "FTAG"}.issubset(out.columns):
        out["Goal_Error"] = (
            out["Expected_Total_Goals"] - (out["FTHG"] + out["FTAG"])
        ).abs()

    return out


def _format_date_range(start, end) -> str:
    if pd.isna(start) or pd.isna(end):
        return ""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.date() == end.date():
        return start.strftime("%d %b")
    if start.year == end.year and start.month == end.month:
        return f"{start.day}–{end.day} {end.strftime('%b')}"
    if start.year == end.year:
        return f"{start.strftime('%d %b')} – {end.strftime('%d %b')}"
    return f"{start.strftime('%d %b %Y')} – {end.strftime('%d %b %Y')}"


def _aggregate_matchweeks(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("Matchweek", as_index=False)
        .agg(
            Matches=("Correct", "size"),
            Correct=("Correct", "sum"),
            Accuracy=("Correct", "mean"),
            Log_Loss=("Log_Loss", "mean"),
            Goals_MAE=("Goal_Error", "mean"),
            Start_Date=("Date", "min"),
            End_Date=("Date", "max"),
        )
        .sort_values("Matchweek")
        .reset_index(drop=True)
    )
    grouped["Date_Range"] = [
        _format_date_range(start, end)
        for start, end in zip(grouped["Start_Date"], grouped["End_Date"])
    ]
    grouped["Cumulative_Matches"] = grouped["Matches"].cumsum()
    grouped["Cumulative_Accuracy"] = grouped["Correct"].cumsum() / grouped["Cumulative_Matches"]
    grouped["Cumulative_Log_Loss"] = (
        (grouped["Log_Loss"] * grouped["Matches"]).cumsum() / grouped["Cumulative_Matches"]
    )
    return grouped


def _accuracy_figure(mw_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=mw_df["Matchweek"],
            y=mw_df["Accuracy"] * 100,
            name="Matchweek accuracy",
            marker_color="#4C78A8",
            customdata=mw_df[["Matches", "Date_Range"]].to_numpy(),
            hovertemplate=(
                "Matchweek %{x}<br>Accuracy: %{y:.1f}%<br>"
                "Matches: %{customdata[0]}<br>%{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mw_df["Matchweek"],
            y=mw_df["Cumulative_Accuracy"] * 100,
            name="Cumulative accuracy",
            mode="lines+markers",
            line=dict(color="#F58518", width=2),
            marker=dict(size=5),
            hovertemplate="Matchweek %{x}<br>Cumulative accuracy: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Accuracy by matchweek", font=dict(size=17)),
        height=390,
        margin=dict(l=10, r=10, t=70, b=30),
        xaxis_title="Matchweek",
        xaxis=dict(range=[mw_df["Matchweek"].min() - 0.7, mw_df["Matchweek"].max() + 0.7]),
        yaxis_title="Accuracy (%)",
        yaxis=dict(range=[0, 100], ticksuffix="%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="closest",
        bargap=0.25,
    )
    return fig


def _log_loss_figure(mw_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=mw_df["Matchweek"],
            y=mw_df["Log_Loss"],
            name="Matchweek log loss",
            marker_color="#E45756",
            customdata=mw_df[["Matches", "Date_Range"]].to_numpy(),
            hovertemplate=(
                "Matchweek %{x}<br>Log loss: %{y:.3f}<br>"
                "Matches: %{customdata[0]}<br>%{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mw_df["Matchweek"],
            y=mw_df["Cumulative_Log_Loss"],
            name="Cumulative log loss",
            mode="lines+markers",
            line=dict(color="#54A24B", width=2),
            marker=dict(size=5),
            hovertemplate="Matchweek %{x}<br>Cumulative log loss: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=math.log(3),
        line_dash="dot",
        line_color="gray",
        annotation_text="Random guessing (1.10)",
        annotation_position="top right",
        annotation_font_size=11,
    )
    upper = max(1.25, float(mw_df["Log_Loss"].max()) * 1.15)
    fig.update_layout(
        title=dict(text="Log loss by matchweek (lower is better)", font=dict(size=17)),
        height=390,
        margin=dict(l=10, r=10, t=70, b=30),
        xaxis_title="Matchweek",
        xaxis=dict(range=[mw_df["Matchweek"].min() - 0.7, mw_df["Matchweek"].max() + 0.7]),
        yaxis_title="Log loss",
        yaxis=dict(range=[0, upper]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="closest",
        bargap=0.25,
    )
    return fig


def _render_freshness(meta: dict, latest_season: str):
    generated_raw = meta.get("generated_at")
    if not generated_raw:
        return
    generated = pd.to_datetime(generated_raw, errors="coerce", utc=True)
    if pd.isna(generated):
        return
    stamp = generated.strftime("%Y-%m-%d %H:%M UTC")
    age_hours = (pd.Timestamp.now(tz="UTC") - generated).total_seconds() / 3600
    if age_hours >= 30:
        st.warning(
            f"Performance history is {age_hours / 24:.1f} days old (last updated {stamp}). "
            "The daily pipeline may have failed — check `logs/pipeline.log`."
        )
    else:
        st.caption(
            f"Out-of-sample evaluation by season and matchweek · updated {stamp} · "
            f"{latest_season} refreshes after each daily run"
        )


def render_performance():
    st.header("📈 Classifier Performance")

    raw_df = load_performance_history()
    if raw_df.empty or not REQUIRED_COLUMNS.issubset(raw_df.columns):
        st.info("No season performance history is available yet.")
        return

    df = _prepare_history(raw_df)
    if df.empty:
        st.info("No season performance history is available yet.")
        return

    meta = load_performance_meta()
    seasons = sorted(df["Season"].unique(), reverse=True)
    _render_freshness(meta, seasons[0])

    st.caption(
        "Each season is scored by a model trained only on earlier seasons, so every "
        "result below is out-of-sample. Season and matchweek views show how accuracy, "
        "probability quality and goal error evolved week by week."
    )

    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        season = st.selectbox("Season", seasons, index=0)
    season_df = df[df["Season"] == season]

    divisions = sorted(season_df["Div"].unique(), key=_division_label)
    with filter_col2:
        selected_div = st.selectbox(
            "League",
            ["ALL"] + divisions,
            format_func=lambda code: "All leagues" if code == "ALL" else _division_label(code),
        )

    view = season_df if selected_div == "ALL" else season_df[season_df["Div"] == selected_div]
    view = view.sort_values(["Date", "Div", "HomeTeam"], kind="stable").reset_index(drop=True)
    if view.empty:
        st.info("No matches found for the selected filters.")
        return

    mw_df = _aggregate_matchweeks(view)
    n_matches = len(view)
    accuracy = float(view["Correct"].mean())
    avg_log_loss = float(view["Log_Loss"].mean())
    goals_mae = float(view["Goal_Error"].mean()) if "Goal_Error" in view.columns else float("nan")

    metric_cols = st.columns(4)
    metric_cols[0].metric("Matches", f"{n_matches:,}")
    metric_cols[1].metric(
        "Accuracy",
        f"{accuracy * 100:.1f}%",
        help="Share of matches where the most likely outcome (home win, draw or away win) matched the final result.",
    )
    metric_cols[2].metric(
        "Log Loss",
        f"{avg_log_loss:.3f}",
        help="Scores the quality of the predicted probabilities; lower is better. Random 1-in-3 guesses average about 1.10.",
    )
    metric_cols[3].metric(
        "Goals MAE",
        f"{goals_mae:.2f}" if pd.notna(goals_mae) else "—",
        help="Average absolute error between predicted and actual total goals.",
    )

    season_info = meta.get("seasons", {}).get(season, {})
    if season_info.get("train_through"):
        st.caption(
            f"Model behind {season}: trained on {season_info.get('train_matches', 0):,} "
            f"matches from earlier seasons (through {season_info['train_through']}). "
            f"{int(round(accuracy * n_matches)):,} of {n_matches:,} predictions correct."
        )

    st.subheader("Matchweek Breakdown")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(_accuracy_figure(mw_df), width="stretch", config={"displayModeBar": False})
    with chart_col2:
        st.plotly_chart(_log_loss_figure(mw_df), width="stretch", config={"displayModeBar": False})

    table = mw_df.copy()
    table["Accuracy_pct"] = table["Accuracy"] * 100
    table["Cumulative_Accuracy_pct"] = table["Cumulative_Accuracy"] * 100
    table_display = table[
        ["Matchweek", "Date_Range", "Matches", "Accuracy_pct", "Log_Loss", "Goals_MAE",
         "Cumulative_Accuracy_pct"]
    ].rename(columns={"Date_Range": "Dates"})

    st.dataframe(
        table_display,
        column_config={
            "Matchweek": st.column_config.NumberColumn("Matchweek", format="%d"),
            "Dates": st.column_config.TextColumn("Dates"),
            "Matches": st.column_config.NumberColumn("Matches", format="%d"),
            "Accuracy_pct": st.column_config.ProgressColumn(
                "Accuracy (%)", format="%.1f", min_value=0, max_value=100
            ),
            "Log_Loss": st.column_config.NumberColumn("Log Loss", format="%.3f"),
            "Goals_MAE": st.column_config.NumberColumn("Goals MAE", format="%.2f"),
            "Cumulative_Accuracy_pct": st.column_config.ProgressColumn(
                "Cumulative Accuracy (%)", format="%.1f", min_value=0, max_value=100
            ),
        },
        hide_index=True,
        width="stretch",
        height=min(38 + 35 * len(table_display), 520),
    )

    with st.expander("Performance by league", expanded=False):
        league_table = (
            view.groupby("Div", as_index=False)
            .agg(
                Matches=("Correct", "size"),
                Accuracy=("Correct", "mean"),
                Log_Loss=("Log_Loss", "mean"),
                Goals_MAE=("Goal_Error", "mean"),
            )
            .sort_values("Matches", ascending=False)
            .reset_index(drop=True)
        )
        league_table.insert(0, "League", league_table["Div"].map(_division_label))
        league_table["Accuracy_pct"] = league_table["Accuracy"] * 100
        st.dataframe(
            league_table[["League", "Matches", "Accuracy_pct", "Log_Loss", "Goals_MAE"]],
            column_config={
                "League": st.column_config.TextColumn("League"),
                "Matches": st.column_config.NumberColumn("Matches", format="%d"),
                "Accuracy_pct": st.column_config.ProgressColumn(
                    "Accuracy (%)", format="%.1f", min_value=0, max_value=100
                ),
                "Log_Loss": st.column_config.NumberColumn("Log Loss", format="%.3f"),
                "Goals_MAE": st.column_config.NumberColumn("Goals MAE", format="%.2f"),
            },
            hide_index=True,
            width="stretch",
            height=min(38 + 35 * len(league_table), 420),
        )

    with st.expander("View match-level predictions", expanded=False):
        detail = view.sort_values(["Date", "Div", "HomeTeam"], ascending=[False, True, True]).copy()
        detail["League"] = detail["Div"].map(_division_label)
        detail["Pick"] = detail["Predicted_Result"].map({"H": "Home win", "D": "Draw", "A": "Away win"})
        detail["Result"] = detail["FTR"].map({"H": "Home win", "D": "Draw", "A": "Away win"})
        detail["Home win %"] = detail["Prob_Home"] * 100
        detail["Draw %"] = detail["Prob_Draw"] * 100
        detail["Away win %"] = detail["Prob_Away"] * 100
        st.dataframe(
            detail[
                ["Date", "Matchweek", "League", "HomeTeam", "AwayTeam", "Pick", "Result",
                 "Home win %", "Draw %", "Away win %", "Correct"]
            ],
            column_config={
                "Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "Matchweek": st.column_config.NumberColumn("MW", format="%d"),
                "League": st.column_config.TextColumn("League"),
                "Home win %": st.column_config.NumberColumn("Home %", format="%.1f"),
                "Draw %": st.column_config.NumberColumn("Draw %", format="%.1f"),
                "Away win %": st.column_config.NumberColumn("Away %", format="%.1f"),
            },
            hide_index=True,
            width="stretch",
            height=380,
        )

    with st.expander("Season overview", expanded=False):
        season_base = df if selected_div == "ALL" else df[df["Div"] == selected_div]
        season_table = (
            season_base.groupby("Season", as_index=False)
            .agg(
                Matches=("Correct", "size"),
                Accuracy=("Correct", "mean"),
                Log_Loss=("Log_Loss", "mean"),
                Goals_MAE=("Goal_Error", "mean"),
            )
            .sort_values("Season")
            .reset_index(drop=True)
        )
        season_table["Accuracy_pct"] = season_table["Accuracy"] * 100
        st.dataframe(
            season_table[["Season", "Matches", "Accuracy_pct", "Log_Loss", "Goals_MAE"]],
            column_config={
                "Season": st.column_config.TextColumn("Season"),
                "Matches": st.column_config.NumberColumn("Matches", format="%d"),
                "Accuracy_pct": st.column_config.ProgressColumn(
                    "Accuracy (%)", format="%.1f", min_value=0, max_value=100
                ),
                "Log_Loss": st.column_config.NumberColumn("Log Loss", format="%.3f"),
                "Goals_MAE": st.column_config.NumberColumn("Goals MAE", format="%.2f"),
            },
            hide_index=True,
            width="stretch",
        )

    with st.expander("How these numbers are calculated", expanded=False):
        st.markdown(
            "- **Out-of-sample seasons:** each season is predicted by a model trained "
            "only on matches from earlier seasons. No result from the season being scored "
            "was available when the model was fitted. The earliest available season "
            "(2022/23) is used as training history only.\n"
            "- **Matchweek:** football-data.co.uk has no round column, so each match is "
            "placed in the round given by the two teams' match numbers in their domestic "
            "league. Rescheduled games can occasionally shift by a week.\n"
            "- **Accuracy:** share of matches where the most likely outcome was correct.\n"
            "- **Log Loss:** rewards confident correct predictions and penalises confident "
            "mistakes; lower is better, and random guessing averages about 1.10.\n"
            "- **Goals MAE:** average absolute difference between predicted and actual "
            "total goals.\n"
            "- **Freshness:** the in-progress season is refreshed after each daily run, "
            "while predictions for matches that have already been played stay fixed."
        )
