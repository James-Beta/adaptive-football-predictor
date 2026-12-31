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

ROLLING_WEEKS = 5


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


def _season_week_start(dates: pd.Series) -> pd.Series:
    """Tuesday-Monday football weeks, matching the adaptive simulation cycle."""
    weekday = dates.dt.weekday  # Monday=0, Tuesday=1
    offset = (weekday - 1) % 7
    return (dates - pd.to_timedelta(offset, unit="D")).dt.normalize()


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

    # Fallbacks in case a history file lacks the derived columns.
    if "Log_Loss" not in out.columns:
        label_idx = out["FTR"].map({"H": 0, "D": 1, "A": 2}).fillna(0).astype(int).to_numpy()
        probs = out[["Prob_Home", "Prob_Draw", "Prob_Away"]].to_numpy(dtype=float)
        actual_prob = probs[np.arange(len(out)), label_idx]
        out["Log_Loss"] = -np.log(np.clip(actual_prob, 1e-15, 1.0))
    if "Goal_Error" not in out.columns and {"Expected_Total_Goals", "FTHG", "FTAG"}.issubset(out.columns):
        out["Goal_Error"] = (
            out["Expected_Total_Goals"] - (out["FTHG"] + out["FTAG"])
        ).abs()

    if "Week_Start" in out.columns:
        out["Week_Start"] = pd.to_datetime(out["Week_Start"], errors="coerce")
    else:
        out["Week_Start"] = pd.NaT
    fallback_weeks = _season_week_start(out["Date"])
    out["Week_Start"] = out["Week_Start"].fillna(fallback_weeks)
    if "Week_End" in out.columns:
        out["Week_End"] = pd.to_datetime(out["Week_End"], errors="coerce")
    else:
        out["Week_End"] = pd.NaT
    out["Week_End"] = out["Week_End"].fillna(out["Week_Start"] + pd.Timedelta(days=6))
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


def _aggregate_weeks(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("Week_Start", as_index=False)
        .agg(
            Matches=("Correct", "size"),
            Correct=("Correct", "sum"),
            Accuracy=("Correct", "mean"),
            Log_Loss=("Log_Loss", "mean"),
            Goals_MAE=("Goal_Error", "mean"),
            Start_Date=("Date", "min"),
            End_Date=("Date", "max"),
        )
        .sort_values("Week_Start")
        .reset_index(drop=True)
    )
    grouped["Week_End"] = grouped["Week_Start"] + pd.Timedelta(days=6)
    grouped["Date_Range"] = [
        _format_date_range(start, end)
        for start, end in zip(grouped["Week_Start"], grouped["Week_End"])
    ]
    grouped["Cumulative_Matches"] = grouped["Matches"].cumsum()
    grouped["Cumulative_Accuracy"] = grouped["Correct"].cumsum() / grouped["Cumulative_Matches"]
    grouped["Cumulative_Log_Loss"] = (
        (grouped["Log_Loss"] * grouped["Matches"]).cumsum() / grouped["Cumulative_Matches"]
    )
    grouped["Cumulative_Goals_MAE"] = (
        (grouped["Goals_MAE"] * grouped["Matches"]).cumsum() / grouped["Cumulative_Matches"]
    )

    rolling_accuracy = []
    rolling_log_loss = []
    rolling_goals_mae = []
    for idx in range(len(grouped)):
        window = grouped.iloc[max(0, idx - ROLLING_WEEKS + 1): idx + 1]
        matches = float(window["Matches"].sum())
        rolling_accuracy.append(float(window["Correct"].sum()) / matches if matches else np.nan)
        rolling_log_loss.append(
            float((window["Log_Loss"] * window["Matches"]).sum()) / matches if matches else np.nan
        )
        rolling_goals_mae.append(
            float((window["Goals_MAE"] * window["Matches"]).sum()) / matches if matches else np.nan
        )
    grouped["Rolling_Accuracy"] = rolling_accuracy
    grouped["Rolling_Log_Loss"] = rolling_log_loss
    grouped["Rolling_Goals_MAE"] = rolling_goals_mae
    return grouped


def _axis_range(values: pd.Series, pad: float, low: float, high: float) -> list[float]:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if vals.empty:
        return [low, high]
    return [
        max(low, float(vals.min()) - pad),
        min(high, float(vals.max()) + pad),
    ]


def _accuracy_figure(wk_df: pd.DataFrame, show_raw: bool) -> go.Figure:
    fig = go.Figure()
    if show_raw:
        fig.add_trace(
            go.Bar(
                x=wk_df["Week_End"],
                y=wk_df["Accuracy"] * 100,
                name=f"Weekly accuracy",
                marker_color="rgba(76, 120, 168, 0.45)",
                customdata=wk_df[["Matches", "Date_Range"]].to_numpy(),
                hovertemplate=(
                    "Week %{customdata[1]}<br>Weekly accuracy: %{y:.1f}%<br>"
                    "Matches: %{customdata[0]}<extra></extra>"
                ),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=wk_df["Week_End"],
            y=wk_df["Rolling_Accuracy"] * 100,
            name=f"{ROLLING_WEEKS}-week rolling accuracy",
            mode="lines+markers",
            line=dict(color="#4C78A8", width=2.4),
            marker=dict(size=5),
            customdata=wk_df[["Date_Range"]].to_numpy(),
            hovertemplate=(
                "Week %{customdata[0]}<br>"
                f"{ROLLING_WEEKS}-week rolling accuracy: %{{y:.1f}}%<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=wk_df["Week_End"],
            y=wk_df["Cumulative_Accuracy"] * 100,
            name="Cumulative accuracy",
            mode="lines",
            line=dict(color="#F58518", width=2.2, dash="dot"),
            customdata=wk_df[["Date_Range"]].to_numpy(),
            hovertemplate=(
                "Week %{customdata[0]}<br>Cumulative accuracy: %{y:.1f}%<extra></extra>"
            ),
        )
    )
    plotted = [wk_df["Rolling_Accuracy"] * 100, wk_df["Cumulative_Accuracy"] * 100]
    if show_raw:
        plotted.append(wk_df["Accuracy"] * 100)
    y_range = _axis_range(pd.concat(plotted, ignore_index=True), 4.0, 0.0, 100.0)
    fig.update_layout(
        title=dict(text="Accuracy trend by week", font=dict(size=17)),
        height=390,
        margin=dict(l=10, r=10, t=70, b=30),
        xaxis_title="Week ending (Tue–Mon cycle)",
        yaxis_title="Accuracy (%)",
        yaxis=dict(range=y_range, ticksuffix="%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="closest",
        bargap=0.25,
    )
    return fig


def _log_loss_figure(wk_df: pd.DataFrame, show_raw: bool) -> go.Figure:
    fig = go.Figure()
    if show_raw:
        fig.add_trace(
            go.Bar(
                x=wk_df["Week_End"],
                y=wk_df["Log_Loss"],
                name="Weekly log loss",
                marker_color="rgba(228, 87, 86, 0.45)",
                customdata=wk_df[["Matches", "Date_Range"]].to_numpy(),
                hovertemplate=(
                    "Week %{customdata[1]}<br>Weekly log loss: %{y:.3f}<br>"
                    "Matches: %{customdata[0]}<extra></extra>"
                ),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=wk_df["Week_End"],
            y=wk_df["Rolling_Log_Loss"],
            name=f"{ROLLING_WEEKS}-week rolling log loss",
            mode="lines+markers",
            line=dict(color="#54A24B", width=2.4),
            marker=dict(size=5),
            customdata=wk_df[["Date_Range"]].to_numpy(),
            hovertemplate=(
                "Week %{customdata[0]}<br>"
                f"{ROLLING_WEEKS}-week rolling log loss: %{{y:.3f}}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=wk_df["Week_End"],
            y=wk_df["Cumulative_Log_Loss"],
            name="Cumulative log loss",
            mode="lines",
            line=dict(color="#E45756", width=2.2, dash="dot"),
            customdata=wk_df[["Date_Range"]].to_numpy(),
            hovertemplate=(
                "Week %{customdata[0]}<br>Cumulative log loss: %{y:.3f}<extra></extra>"
            ),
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
    plotted = [wk_df["Rolling_Log_Loss"], wk_df["Cumulative_Log_Loss"]]
    if show_raw:
        plotted.append(wk_df["Log_Loss"])
    y_range = _axis_range(pd.concat(plotted, ignore_index=True), 0.04, 0.0, 1.6)
    upper = max(1.15, y_range[1] * 1.08)
    fig.update_layout(
        title=dict(text="Log loss trend by week (lower is better)", font=dict(size=17)),
        height=390,
        margin=dict(l=10, r=10, t=70, b=30),
        xaxis_title="Week ending (Tue–Mon cycle)",
        yaxis_title="Log loss",
        yaxis=dict(range=[0, upper]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="closest",
        bargap=0.25,
    )
    return fig


def _render_freshness(meta: dict):
    generated_raw = meta.get("generated_at")
    if not generated_raw:
        return
    generated = pd.to_datetime(generated_raw, errors="coerce", utc=True)
    if pd.isna(generated):
        return
    stamp = generated.strftime("%Y-%m-%d %H:%M UTC")
    age_days = (pd.Timestamp.now(tz="UTC") - generated).total_seconds() / 86400
    st.caption(
        f"2026/27 genuine weekly walk-forward evaluation · updated {stamp} · "
        "advances automatically after each completed week"
    )
    # The archive is intentionally unchanged between completed weeks, so only
    # flag a long gap (well beyond the normal weekly cadence).
    if age_days >= 10:
        st.info(
            f"No new completed week has been added for {age_days:.1f} days "
            f"(last updated {stamp}). If the season is active, check "
            "`logs/pipeline.log` to confirm the daily run is reaching the training step."
        )


def render_performance():
    st.header("📈 Classifier Performance")

    raw_df = load_performance_history()
    if raw_df.empty or not REQUIRED_COLUMNS.issubset(raw_df.columns):
        st.info("No 2026/27 performance history is available yet.")
        return

    df = _prepare_history(raw_df)
    if df.empty:
        st.info("No 2026/27 performance history is available yet.")
        return

    meta = load_performance_meta()
    season = str(meta.get("season", "2026/27"))
    df = df[df["Season"] == season].reset_index(drop=True)
    if df.empty:
        st.info(f"No {season} performance history is available yet.")
        return

    _render_freshness(meta)
    st.caption(
        f"Every {season} match was predicted before its week's results were known. "
        "After each completed week the model learned from the new results via an "
        "incremental update or a planned rebuild (discarding old trees). Only "
        "pre-match odds and recent team form are used — never post-match statistics. "
        "Probabilities blend the learned model with the pre-match market odds."
    )

    divisions = sorted(df["Div"].unique(), key=_division_label)
    selected_div = st.selectbox(
        "League",
        ["ALL"] + divisions,
        format_func=lambda code: "All leagues" if code == "ALL" else _division_label(code),
    )

    view = df if selected_div == "ALL" else df[df["Div"] == selected_div]
    view = view.sort_values(["Date", "Div", "HomeTeam"], kind="stable").reset_index(drop=True)
    if view.empty:
        st.info("No matches found for the selected filters.")
        return

    wk_df = _aggregate_weeks(view)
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

    if meta:
        parts = []
        if meta.get("initial_training_matches"):
            parts.append(
                f"started from {int(meta['initial_training_matches']):,} pre-season matches"
                + (
                    f" ({int(meta.get('initial_training_window_days', 0))}-day window)"
                    if meta.get("initial_training_window_days") else ""
                )
                + f" through {meta.get('initial_training_cutoff', 'season start')}"
            )
        if meta.get("weeks_processed") is not None:
            parts.append(f"{int(meta['weeks_processed'])} weeks processed")
        if meta.get("incremental_updates") is not None or meta.get("rebuild_updates") is not None:
            parts.append(
                f"{int(meta.get('incremental_updates', 0))} incremental updates, "
                f"{int(meta.get('rebuild_updates', 0))} full rebuilds"
            )
        if meta.get("simulation_through"):
            parts.append(f"results through {meta['simulation_through']}")
        if parts:
            st.caption(
                "Model behind 2026/27: " + "; ".join(parts) + ". "
                f"{int(round(accuracy * n_matches)):,} of {n_matches:,} predictions correct."
            )

    st.subheader("Weekly Trends")
    show_raw = st.toggle(
        "Show raw weekly results",
        value=False,
        help="Overlay the noisy single-week bars behind the cumulative and rolling trend lines.",
    )
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            _accuracy_figure(wk_df, show_raw),
            width="stretch",
            config={"displayModeBar": False},
        )
    with chart_col2:
        st.plotly_chart(
            _log_loss_figure(wk_df, show_raw),
            width="stretch",
            config={"displayModeBar": False},
        )

    table = wk_df.copy()
    table["Accuracy_pct"] = table["Accuracy"] * 100
    table["Rolling_Accuracy_pct"] = table["Rolling_Accuracy"] * 100
    table["Cumulative_Accuracy_pct"] = table["Cumulative_Accuracy"] * 100
    table_display = table[
        ["Date_Range", "Matches", "Accuracy_pct", "Rolling_Accuracy_pct",
         "Cumulative_Accuracy_pct", "Log_Loss", "Rolling_Log_Loss",
         "Rolling_Goals_MAE"]
    ].rename(columns={
        "Date_Range": "Week",
        "Accuracy_pct": "Weekly Accuracy (%)",
        "Rolling_Accuracy_pct": f"{ROLLING_WEEKS}-wk Rolling Accuracy (%)",
        "Cumulative_Accuracy_pct": "Cumulative Accuracy (%)",
        "Log_Loss": "Weekly Log Loss",
        "Rolling_Log_Loss": f"{ROLLING_WEEKS}-wk Rolling Log Loss",
        "Rolling_Goals_MAE": f"{ROLLING_WEEKS}-wk Rolling Goals MAE",
    })

    st.dataframe(
        table_display,
        column_config={
            "Week": st.column_config.TextColumn("Week"),
            "Matches": st.column_config.NumberColumn("Matches", format="%d"),
            "Weekly Accuracy (%)": st.column_config.NumberColumn("Weekly Acc %", format="%.1f"),
            f"{ROLLING_WEEKS}-wk Rolling Accuracy (%)": st.column_config.NumberColumn(
                f"{ROLLING_WEEKS}-wk Rolling Acc %", format="%.1f"
            ),
            "Cumulative Accuracy (%)": st.column_config.NumberColumn(
                "Cumulative Acc %", format="%.1f"
            ),
            "Weekly Log Loss": st.column_config.NumberColumn("Weekly LL", format="%.3f"),
            f"{ROLLING_WEEKS}-wk Rolling Log Loss": st.column_config.NumberColumn(
                f"{ROLLING_WEEKS}-wk Rolling LL", format="%.3f"
            ),
            f"{ROLLING_WEEKS}-wk Rolling Goals MAE": st.column_config.NumberColumn(
                f"{ROLLING_WEEKS}-wk Rolling Goals MAE", format="%.2f"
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

    with st.expander("How these numbers are calculated", expanded=False):
        st.markdown(
            "- **Genuine weekly walk-forward:** the model was trained only on matches "
            "before the 2026/27 season began. For each Tuesday–Monday week, fixtures "
            "were predicted before that week's results were known; only afterwards did "
            "the model learn from them (incremental boosting most weeks, full rebuild "
            "with old trees discarded on a fixed schedule or when drift is detected).\n"
            "- **Leak-free inputs:** predictions use only pre-match betting odds "
            "(stored as implied probabilities) and each team's trailing five-match "
            "rolling form. Post-match statistics such as shots, corners and cards are "
            "never model inputs. The predicted probabilities are a small geometric "
            "blend of the learned model and the normalised pre-match market odds.\n"
            "- **Accuracy:** share of matches where the most likely outcome was correct.\n"
            "- **Log Loss:** rewards confident correct predictions and penalises confident "
            "mistakes; lower is better, and random guessing averages about 1.10.\n"
            "- **Goals MAE:** average absolute difference between predicted and actual "
            "total goals.\n"
            "- **Trends:** the default charts show cumulative and match-weighted "
            f"{ROLLING_WEEKS}-week rolling metrics; raw single-week bars are available "
            "with the toggle above. Single weeks contain relatively few matches, so "
            "raw weekly values swing much more than the trends.\n"
            "- **Freshness:** new completed weeks are appended after the daily run; "
            "predictions for matches that have already been played stay fixed, and "
            "the page is rebuilt only if historical data or model configuration changes."
        )
