"""
Prediction History & Tracking panel for the Streamlit dashboard
(GitHub issue #7, part 2).

Shows every saved next-day forecast for a ticker, fills in what actually
happened once the target trading day has closed, and compares the models
on real out-of-sample results: MAE, RMSE and directional accuracy.

The data comes from the backend endpoints added in part 1:
    /history/{ticker}          saved forecasts (and fills in actual prices)
    /history/{ticker}/metrics  accuracy per model
    /history/{ticker}/export   CSV download

The helper functions at the top only reshape data, with no Streamlit
calls, so they can be tested without running the dashboard.
"""

import altair as alt
import pandas as pd
import requests
import streamlit as st


BLACK = "#0A0A0A"
BORDER = "#333333"
WHITE = "#FFFFFF"
GRAY = "#A3A3A3"
GREEN = "#22C55E"
RED = "#EF4444"
GOLD = "#D4B76A"

# Same colors the dashboard uses for each model elsewhere.
MODEL_COLORS = {
    "Actual": WHITE,
    "Linear Regression": GREEN,
    "Random Forest": RED,
    "Random Forest - Optimized": GOLD,
    "LSTM": "#60A5FA",
    "Temporal CNN": "#C084FC",
    "Baseline": GRAY
}

EXTRA_COLORS = ["#F472B6", "#2DD4BF", "#FB923C", "#A3E635"]

SCOPES = {
    "Same target dates": "common",
    "All forecasts": "all"
}


# ==========================================
# DATA HELPERS (no Streamlit calls)
# ==========================================

def flatten_history(history):
    """One row per model prediction, newest target date first."""
    rows = []

    for run in history:
        for prediction in run["predictions"]:
            rows.append({
                "Target Date": run["target_date"],
                "Reference Date": run.get("reference_date"),
                "Model": prediction["model"],
                "Reference Price": run["reference_price"],
                "Predicted Price": prediction["predicted_price"],
                "Actual Price": prediction["actual_price"],
                "Error": prediction["error"],
                "Absolute Error": prediction["absolute_error"],
                "Direction Correct": prediction["direction_correct"],
                "Signal": run["trading_signal"],
                "Status": run["status"].title()
            })

    columns = [
        "Target Date", "Reference Date", "Model", "Reference Price",
        "Predicted Price", "Actual Price", "Error", "Absolute Error",
        "Direction Correct", "Signal", "Status"
    ]

    return pd.DataFrame(rows, columns=columns)


def summarize_history(history):
    """Counts for the summary cards."""
    complete = sum(1 for run in history if run["status"] == "complete")

    return {
        "total": len(history),
        "complete": complete,
        "pending": len(history) - complete
    }


def metrics_table(metrics, scope="common"):
    """
    Accuracy table for one scope: "common" (same target dates for every
    model) or "all" (every completed forecast of each model).
    """
    rows = []

    for model in metrics.get("models", []):
        score = model[scope]

        rows.append({
            "Model": model["model"],
            "MAE ($)": score["mae"],
            "RMSE ($)": score["rmse"],
            "Directional Accuracy (%)": score["directional_accuracy"],
            "Forecasts": score["count"],
            "Direction Calls": score["direction_count"]
        })

    table = pd.DataFrame(rows, columns=[
        "Model", "MAE ($)", "RMSE ($)", "Directional Accuracy (%)",
        "Forecasts", "Direction Calls"
    ])

    # Lowest error first; models without a score go last.
    return table.sort_values(
        "MAE ($)", na_position="last", kind="stable"
    ).reset_index(drop=True)


def best_model(table):
    """
    The model with the lowest MAE, and whether it beat the Baseline
    (yesterday's price). Returns None when nothing has been scored.
    """
    scored = table.dropna(subset=["MAE ($)"])
    scored = scored[scored["Forecasts"] > 0]

    if scored.empty:
        return None

    best = scored.iloc[0]
    baseline = scored[scored["Model"] == "Baseline"]

    if baseline.empty or best["Model"] == "Baseline":
        beats_baseline = None
    else:
        beats_baseline = bool(best["MAE ($)"] < baseline.iloc[0]["MAE ($)"])

    return {
        "model": best["Model"],
        "mae": float(best["MAE ($)"]),
        "beats_baseline": beats_baseline
    }


def actual_vs_predicted(rows):
    """
    Long-format data for the actual-vs-predicted chart: one "Actual"
    line plus one line per model, by target date. Pending forecasts
    contribute predictions only.
    """
    if rows.empty:
        return pd.DataFrame(columns=["Target Date", "Series", "Price"])

    predicted = rows[["Target Date", "Model", "Predicted Price"]].rename(
        columns={"Model": "Series", "Predicted Price": "Price"}
    )

    actual = (
        rows.dropna(subset=["Actual Price"])
        .groupby("Target Date", as_index=False)["Actual Price"].first()
        .rename(columns={"Actual Price": "Price"})
    )
    actual["Series"] = "Actual"

    chart = pd.concat(
        [actual[["Target Date", "Series", "Price"]], predicted],
        ignore_index=True
    )
    chart["Target Date"] = pd.to_datetime(chart["Target Date"])

    return chart.sort_values(["Target Date", "Series"]).reset_index(drop=True)


def error_rows(rows):
    """Completed predictions only, for the error chart."""
    completed = rows.dropna(subset=["Error"]).copy()
    completed["Target Date"] = pd.to_datetime(completed["Target Date"])
    return completed


def series_colors(names):
    """A consistent color for every series, including new models."""
    colors = []
    extra = iter(EXTRA_COLORS * 3)

    for name in names:
        colors.append(MODEL_COLORS.get(name) or next(extra))

    return colors


# ==========================================
# CHARTS
# ==========================================

def _style(chart):
    return (
        chart.configure(background=BLACK)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=GRAY,
            titleColor=WHITE,
            gridColor=BORDER,
            domainColor=BORDER,
            tickColor=BORDER
        )
        .configure_legend(
            labelColor=WHITE,
            titleColor=WHITE,
            orient="bottom"
        )
    )


def _price_chart(data):
    names = ["Actual"] + sorted(
        name for name in data["Series"].unique() if name != "Actual"
    )

    color = alt.Color(
        "Series:N",
        scale=alt.Scale(domain=names, range=series_colors(names)),
        legend=alt.Legend(title=None)
    )

    tooltip = [
        alt.Tooltip("Target Date:T", format="%b %d, %Y"),
        alt.Tooltip("Series:N"),
        alt.Tooltip("Price:Q", format="$.2f")
    ]

    base = alt.Chart(data).encode(
        x=alt.X("Target Date:T", title="Target Date"),
        y=alt.Y(
            "Price:Q",
            title="Stock Price ($)",
            scale=alt.Scale(zero=False)
        ),
        color=color,
        tooltip=tooltip
    )

    lines = base.mark_line(strokeWidth=2)
    points = base.mark_point(size=70, filled=True)

    # The actual price is drawn thicker and on top so it stands out.
    actual_only = base.transform_filter(alt.datum.Series == "Actual")
    actual_line = actual_only.mark_line(strokeWidth=4)
    actual_points = actual_only.mark_point(
        size=160, filled=True, stroke=BLACK, strokeWidth=2
    )

    return _style(
        (lines + points + actual_line + actual_points)
        .properties(height=380)
        # Drag to pan, Shift + scroll to zoom; plain scrolling scrolls the page.
        .add_params(alt.selection_interval(
            bind="scales",
            zoom="wheel![event.shiftKey]"
        ))
    )


def _error_chart(data):
    names = sorted(data["Model"].unique())

    bars = alt.Chart(data).mark_bar(
        cornerRadiusTopLeft=3,
        cornerRadiusTopRight=3
    ).encode(
        x=alt.X("yearmonthdate(Target Date):O", title="Target Date"),
        xOffset=alt.XOffset("Model:N", sort=names),
        y=alt.Y("Error:Q", title="Prediction Error ($)"),
        color=alt.Color(
            "Model:N",
            scale=alt.Scale(domain=names, range=series_colors(names)),
            legend=alt.Legend(title=None)
        ),
        tooltip=[
            alt.Tooltip("Target Date:T", format="%b %d, %Y"),
            alt.Tooltip("Model:N"),
            alt.Tooltip("Predicted Price:Q", format="$.2f"),
            alt.Tooltip("Actual Price:Q", format="$.2f"),
            alt.Tooltip("Error:Q", format="+$.2f")
        ]
    )

    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
        color=GRAY,
        strokeDash=[4, 4]
    ).encode(y="y:Q")

    return _style((bars + zero).properties(height=320))


def _metric_chart(table, column, title):
    data = table.dropna(subset=[column])

    chart = alt.Chart(data).mark_bar(
        cornerRadiusTopLeft=5,
        cornerRadiusTopRight=5
    ).encode(
        x=alt.X(
            "Model:N",
            sort=None,
            title=None,
            axis=alt.Axis(labelAngle=-30, labelLimit=300)
        ),
        y=alt.Y(f"{column}:Q", title=title),
        color=alt.Color(
            "Model:N",
            scale=alt.Scale(
                domain=list(data["Model"]),
                range=series_colors(data["Model"])
            ),
            legend=None
        ),
        tooltip=["Model:N", alt.Tooltip(f"{column}:Q", format=".3f"), "Forecasts:Q"]
    )

    return _style(chart.properties(height=300))


# ==========================================
# LOADING DATA
# ==========================================

def _load(ticker, api_get):
    """Fetch history (which fills in actual prices) and then metrics."""
    history = api_get(f"/history/{ticker}", timeout=60)

    # History already filled in the actual prices, so skip a second update.
    metrics = api_get(f"/history/{ticker}/metrics?refresh=false", timeout=30)

    return {"history": history, "metrics": metrics}


def _download_csv(ticker, api_url):
    response = requests.get(f"{api_url}/history/{ticker}/export", timeout=30)
    response.raise_for_status()
    return response.content


# ==========================================
# PANEL
# ==========================================

def _render_update_notice(update):
    if not update:
        return

    if update.get("error"):
        st.warning(
            "Actual prices could not be updated right now. "
            f"Showing saved history. ({update['error']})"
        )
        return

    if update.get("updated"):
        count = update["updated"]
        st.success(
            f"Filled in actual prices for {count} completed "
            f"forecast{'s' if count != 1 else ''}."
        )

    for skipped in update.get("skipped", []):
        st.caption(
            f"{skipped['target_date']}: {skipped['reason']}"
        )


def _render_summary(history, best):
    counts = summarize_history(history)

    columns = st.columns(3)

    columns[0].metric("Saved Forecasts", counts["total"])
    columns[1].metric("Completed", counts["complete"])
    columns[2].metric("Waiting for Close", counts["pending"])

    if best is None:
        return

    # Model names are long, so this is a full-width line, not a card.
    message = (
        f"**Most accurate so far: {best['model']}** "
        f"(average error ${best['mae']:,.2f})"
    )

    if best["model"] == "Baseline":
        st.info(
            message + ". No model has beaten simply repeating "
            "yesterday's closing price yet."
        )
    elif best["beats_baseline"]:
        st.success(message + ", better than the Baseline.")
    else:
        st.info(message + ".")


def _render_metrics(metrics):
    st.markdown("#### Model Accuracy on Real Forecasts")

    scope_label = st.segmented_control(
        "Compare models on",
        options=list(SCOPES),
        default="Same target dates",
        key="history_metric_scope"
    ) or "Same target dates"

    scope = SCOPES[scope_label]
    table = metrics_table(metrics, scope)

    if scope == "common":
        dates = metrics.get("common_target_dates", [])
        st.caption(
            f"Every model is scored on the same {len(dates)} target "
            f"date{'s' if len(dates) != 1 else ''}, so the comparison is fair."
        )
    else:
        st.caption(
            "Each model is scored on all of its completed forecasts. "
            "Models added later may cover fewer dates."
        )

    display = table.copy()

    for column in ["MAE ($)", "RMSE ($)"]:
        display[column] = display[column].map(
            lambda v: "N/A" if pd.isna(v) else f"${v:,.2f}"
        )

    display["Directional Accuracy (%)"] = display[
        "Directional Accuracy (%)"
    ].map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%")

    st.dataframe(display, hide_index=True, width="stretch")

    st.caption(
        "MAE is the average dollar error. RMSE weighs large misses more "
        "heavily. Directional accuracy counts only forecasts that called "
        "a move, so the Baseline (yesterday's price) has none."
    )

    if table["MAE ($)"].notna().any():
        left, right = st.columns(2)

        with left:
            st.altair_chart(
                _metric_chart(table, "MAE ($)", "Mean Absolute Error ($)"),
                width="stretch"
            )

        with right:
            if table["Directional Accuracy (%)"].notna().any():
                st.altair_chart(
                    _metric_chart(
                        table,
                        "Directional Accuracy (%)",
                        "Directional Accuracy (%)"
                    ),
                    width="stretch"
                )

    return table


def _render_charts(rows):
    models = sorted(rows["Model"].unique())

    selected = st.multiselect(
        "Models to show",
        options=models,
        default=models,
        key="history_chart_models"
    )

    filtered = rows[rows["Model"].isin(selected)]

    st.markdown("#### Actual vs. Predicted")

    price_data = actual_vs_predicted(filtered)

    if price_data.empty:
        st.info("Select at least one model.")
    else:
        st.altair_chart(_price_chart(price_data), width="stretch")
        st.caption(
            "Thick white line: the actual closing price on each target "
            "date. Points without an actual price are still waiting for "
            "their trading day to close."
        )

    st.markdown("#### Prediction Errors")

    errors = error_rows(filtered)

    if errors.empty:
        st.info("Errors appear once a target trading day has closed.")
    else:
        st.altair_chart(_error_chart(errors), width="stretch")
        st.caption(
            "Above zero: the model predicted too high. "
            "Below zero: too low."
        )


def _render_table(rows, ticker, api_url):
    st.markdown("#### Forecast Log")

    display = rows.copy()

    for column in [
        "Reference Price", "Predicted Price", "Actual Price",
        "Error", "Absolute Error"
    ]:
        display[column] = display[column].map(
            lambda v: "" if pd.isna(v) else f"${v:,.2f}"
        )

    # Forecasts saved before reference dates were stored have none.
    display["Reference Date"] = display["Reference Date"].fillna("")

    display["Direction Correct"] = display["Direction Correct"].map(
        {True: "Yes", False: "No"}
    ).fillna("")

    st.dataframe(display, hide_index=True, width="stretch")

    try:
        csv = _download_csv(ticker, api_url)

        st.download_button(
            "Download History (CSV)",
            data=csv,
            file_name=f"{ticker}_prediction_history.csv",
            mime="text/csv",
            key="history_download"
        )
    except requests.RequestException as error:
        st.caption(f"CSV export unavailable: {error}")


def _render_history_content(ticker, api_get, api_url, in_tab=False):
    ticker = str(ticker).upper()

    # Inside its own dashboard tab the section needs no divider or
    # show/hide toggle.
    if not in_tab:
        st.divider()

    st.subheader("Prediction History & Tracking")

    st.caption(
        "Saved next-day forecasts compared with what actually happened"
    )

    if not in_tab and not st.toggle(
        "Show Prediction History",
        value=False,
        key="show_history_panel"
    ):
        return

    cache_key = f"history_result_{ticker}"

    refresh = st.button(
        f"Refresh History - {ticker}",
        key="refresh_history",
        width="stretch"
    )

    if refresh or cache_key not in st.session_state:
        with st.spinner(f"Loading prediction history for {ticker}..."):
            try:
                st.session_state[cache_key] = _load(ticker, api_get)
            except Exception as error:
                st.session_state.pop(cache_key, None)
                st.error(f"Prediction history unavailable: {error}")
                return

    result = st.session_state[cache_key]
    history = result["history"]["history"]

    _render_update_notice(result["history"].get("update"))

    if not history:
        st.info(
            f"No saved forecasts for {ticker} yet. Each time you click "
            "Analyze Stock, the next-day forecast is saved here. Its "
            "accuracy appears after that trading day closes."
        )
        return

    table = metrics_table(result["metrics"], "common")
    _render_summary(history, best_model(table))

    rows = flatten_history(history)

    if result["metrics"].get("completed_forecasts"):
        _render_metrics(result["metrics"])
    else:
        st.info(
            "Accuracy metrics appear after the first target trading day "
            "closes."
        )

    _render_charts(rows)
    _render_table(rows, ticker, api_url)

    st.caption(
        "Prices are kept comparable after dividends and stock splits. "
        "Educational research, not financial advice."
    )


def render_history_panel(ticker, api_get, api_url, in_tab=False):

    with st.container(key="history_panel"):

        st.markdown("""
        <style>
        .st-key-history_panel [data-testid="stMetricValue"] {
            font-size: 28px !important;
            font-weight: 700 !important;
        }
        .st-key-history_panel [data-testid="stCaptionContainer"] p {
            font-size: 15px !important;
        }
        /* Model filter tags: the app theme makes them white on white. */
        .st-key-history_panel [data-tag] {
            background-color: #D4B76A !important;
        }
        .st-key-history_panel [data-tag] span,
        .st-key-history_panel [data-tag] svg {
            color: #0A0A0A !important;
            fill: #0A0A0A !important;
        }
        </style>
        """, unsafe_allow_html=True)

        _render_history_content(ticker, api_get, api_url, in_tab)
