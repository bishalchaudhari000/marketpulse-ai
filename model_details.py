"""Additive model explorer for MarketPulse AI. Run once to install sidebar hooks."""
from pathlib import Path
import re
import sys
from datetime import datetime

MODEL_NAMES = {
    "Linear Regression": "Linear Regression",
    "Random Forest": "Random Forest",
    "Random Forest - Optimized": "Random Forest - Optimized",
    "LSTM": "LSTM Neural Network",
    "Temporal CNN": "Temporal CNN",
    "Baseline": "Baseline",
}

INFO = {
    "Linear Regression": (
        "Fits a linear relationship between the five previous daily closing prices and the next closing price.",
        r"\hat y_{t+1}=b+\sum_{i=0}^{4}w_i y_{t-i}",
        ["Five previous closing prices", "Linear regression (least squares)", "One predicted closing price"],
        {"Historical data requested": "2 years", "Inputs": "5 lagged closes", "Training / testing": "80% / 20%, chronological", "Estimator": "scikit-learn LinearRegression"},
        "Linear relationships may miss nonlinear market behavior. A close-looking price chart does not necessarily imply strong directional accuracy.",
        "models.py"),
    "Random Forest": (
        "Averages price forecasts from many regression trees trained using the lagged daily closing prices.",
        r"\hat y(x)=\frac{1}{M}\sum_{j=1}^{M}T_j(x)",
        ["Five previous closing prices", "100 regression trees", "Average tree predictions"],
        {"Historical data requested": "2 years", "Inputs": "5 lagged closes", "Training / testing": "80% / 20%, chronological", "Trees": "100", "Maximum depth": "15", "Random seed": "42"},
        "Standard regression forests cannot extrapolate beyond their training target range. This can cause predictions to flatten when prices rise beyond past levels.",
        "models.py"),

    "Random Forest - Optimized": (
        "Predicts daily percentage returns rather than "
        "absolute closing prices. The predicted return "
        "is converted into a next-day closing price.",

        r"\hat r_{t+1}=\frac{1}{100}\sum_{j=1}^{100}T_j(x_t),\quad \hat P_{t+1}=P_t(1+\hat r_{t+1})",

        [
            "Four historical daily percentage returns",
            "100 shallow regression trees",
            "Average predicted percentage return",
            "Convert predicted return into closing price"
        ],

        {
            "Historical data requested": "2 years",
            "Input features": "4 lagged daily returns",
            "Prediction target": "Next-day percentage return",
            "Training / testing": "80% / 20%, chronological",
            "Trees": "100",
            "Maximum depth": "2",
            "Minimum samples per leaf": "1",
            "Random seed": "42",
            "Estimator": "RandomForestRegressor",
            "Research": "COMPE 510 Experiments 2-5"
        },

        "The return-based target addresses the original "
        "forest's absolute-price extrapolation limitation. "
        "Shallow trees reduce overfitting. Experiment 5 "
        "reduced MAE on all six evaluated stocks, but the "
        "model did not consistently beat the persistence "
        "baseline. Directional predictions remain experimental.",

        "optimized_rf.py"
    ),
    "LSTM": (
        "A recurrent neural network processes five consecutive daily closing prices in order and produces a price forecast.",
        r"h_t=o_t\odot\tanh(c_t)",
        ["Five normalized closing prices (5 x 1)", "LSTM layer: 32 units", "Dense output: 1 unit"],
        {"Historical data requested": "2 years", "Training / validation / testing": "70% / 10% / 20%, chronological", "Scaling": "MinMaxScaler fitted to training prices", "Optimizer": "Adam", "Loss": "MSE", "Maximum epochs": "100", "Batch size": "32", "Early stopping patience": "10"},
        "Neural networks can overfit noisy financial data. The existing API does not supply historical LSTM predictions for a separate test chart.",
        "lstm_model.py"),
    "Temporal CNN": (
        "A temporal convolutional network slides learned filters over the last 30 daily returns. "
        "Causal filters only look at past days, and dilated filters skip 1, 2, 4 and 8 days, so four "
        "small layers see the whole 30-day window. It predicts tomorrow's percentage return and converts "
        "it into a closing price, which avoids the price-range problem of price-level models.",
        r"\hat r_{t+1}=f_\theta(r_{t-29},\dots,r_t),\quad \hat P_{t+1}=P_t\,(1+\hat r_{t+1})",
        [
            "Last 30 daily returns, standardized with training statistics (30 x 1)",
            "4 dilated causal Conv1D blocks: 32 filters, kernel 3, dilations 1 / 2 / 4 / 8, residual connections",
            "Last time step → Dense 16 (ReLU) → Dense 1",
            "Predicted return converted into the next closing price",
        ],
        {
            "Historical data requested": "5 years",
            "Input window": "30 daily returns (receptive field 31 days)",
            "Prediction target": "Next-day percentage return",
            "Training / validation / testing": "70% / 10% / 20%, chronological",
            "Scaling": "Mean and standard deviation of training returns",
            "Optimizer": "Adam (learning rate 0.001)",
            "Loss": "Huber (robust to rare large moves)",
            "Dropout": "0.1",
            "Maximum epochs": "100",
            "Batch size": "32",
            "Early stopping patience": "10",
            "Random seed": "42",
        },
        "Daily returns are mostly noise, so the network's forecasts stay close to the previous close and its "
        "error ends up near the persistence baseline rather than clearly below it. Its test period (the last "
        "20% of five years) is longer than the other models' test period, so compare test MAE with the "
        "baseline over the same period, shown above as the baseline MAE.",
        "temporal_cnn_model.py"),
    "Baseline": (
        "A persistence forecast uses the most recent daily closing price as the next predicted closing price. No model fitting is needed.",
        r"\hat y_{t+1}=y_t",
        ["Most recent closing price", "Copy the price", "Next-day forecast"],
        {"Historical data requested": "2 years", "Input": "Previous daily close", "Testing": "Same holdout as linear regression and random forest", "Fitting": "None"},
        "It assumes no price change. The current API reports MAE but does not report baseline directional accuracy.",
        "models.py"),
}


def render_model_buttons():
    import streamlit as st
    selected = None
    for key, name in MODEL_NAMES.items():
        if st.button(name, key=f"model_explorer_{key}", width="stretch"):
            selected = key
    return selected



def render_optimization_results(ticker, limitation):

    import streamlit as st
    import pandas as pd
    import altair as alt

    st.subheader("Optimization Results")

    csv_path = Path(__file__).resolve().parent / "experiment_5_results.csv"

    if not csv_path.exists():
        st.info("Experimental results file not found.")
        st.write(limitation)
        return

    df = pd.read_csv(csv_path)
    selected = df[df["Stock"].str.upper() == str(ticker).upper()]

    improved = int(
        (df["Optimized_MAE"] < df["Original_MAE"]).sum()
    )

    if not selected.empty:

        r = selected.iloc[0]

        original = float(r["Original_MAE"])
        optimized = float(r["Optimized_MAE"])
        baseline = float(r["Baseline_MAE"])
        reduction = float(r["MAE_Improvement_%"])

        st.caption(f"{ticker} - Experiment 5 | Saved research results")

        a, b, c = st.columns(3)

        a.metric("Original MAE", f"${original:.2f}")
        b.metric("Optimized MAE", f"${optimized:.2f}")
        c.metric("Error reduction", f"{reduction:.2f}%")

        labels = [
            "Original Random Forest",
            "Optimized Random Forest",
            "Persistence Baseline"
        ]

        chart_data = pd.DataFrame({
            "Model": labels,
            "MAE": [original, optimized, baseline]
        })

        base = alt.Chart(chart_data).encode(
            y=alt.Y(
                "Model:N",
                sort=labels,
                title=None,
                axis=alt.Axis(
                    labelFontSize=14,
                    labelLimit=300
                )
            ),
            x=alt.X(
                "MAE:Q",
                axis=None,
                scale=alt.Scale(
                    domain=[0, max(original, optimized, baseline)*1.25]
                )
            )
        )

        bars = base.mark_bar(
            size=20,
            cornerRadiusEnd=4
        ).encode(
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(
                    domain=labels,
                    range=["#D46A6A", "#D4B76A", "#888888"]
                ),
                legend=None
            ),
            tooltip=["Model:N", alt.Tooltip("MAE:Q", format="$.4f")]
        )

        text = base.mark_text(
            align="left",
            dx=7,
            fontSize=14,
            color="#FFFFFF"
        ).encode(
            text=alt.Text("MAE:Q", format="$.2f")
        )

        st.altair_chart(
            (bars + text).properties(height=110)
            .configure_view(stroke=None),
            width="stretch"
        )

        st.markdown("**Research Conclusion**")

        company_names = {
            "AAPL": "Apple",
            "MSFT": "Microsoft",
            "NVDA": "NVIDIA",
            "TSLA": "Tesla",
            "AMZN": "Amazon",
            "GOOGL": "Alphabet"
        }

        company = company_names.get(str(ticker).upper(), str(ticker))

        accuracy = float(r["Optimized_Accuracy"])
        majority = float(r["Majority_Accuracy"])

        # 1. PERFORMANCE IMPROVEMENT

        st.markdown("**Performance Improvement**")

        if reduction > 0:
            performance = (
                f"Optimization reduced prediction error by "
                f"{reduction:.2f}% for {company}. "
            )
        else:
            performance = (
                f"Optimization did not reduce prediction error "
                f"for {company}. "
            )

        st.write(
            performance +
            "Predicting percentage changes instead of absolute "
            "stock prices addresses the original model's "
            "difficulty estimating prices beyond its historical "
            "training range."
        )

        # 2. GENERALIZATION

        st.markdown("**Generalization and Model Reliability**")

        st.write(
            "Restricting the complexity of the decision trees "
            "helped reduce overfitting in our development experiments. "
            f"Across {len(df)} evaluated stocks, the optimized "
            f"model produced lower prediction errors in "
            f"{improved} cases compared with the original Random Forest."
        )

        # 3. PREDICTIVE LIMITATIONS

        st.markdown("**Predictive Limitations**")

        if optimized < baseline:

            skill = 100 * (1 - optimized / baseline)

            price_text = (
                f"For {company}, the optimized model was more "
                f"accurate than simply using the previous day's "
                f"closing price, reducing error by {skill:.2f}% "
                f"relative to that benchmark. "
            )

        elif optimized > baseline:

            price_text = (
                f"Despite these improvements, simply using "
                f"the previous day's closing price remained "
                f"more accurate for {company}. "
            )

        else:

            price_text = (
                "The optimized model and the previous day's "
                "closing price achieved the same prediction error. "
            )

        difference = round(accuracy - majority, 2)

        if difference > 0:

            direction_text = (
                f"Directional accuracy reached {accuracy:.2f}%, "
                f"exceeding the simple majority-direction benchmark "
                f"by {difference:.2f} percentage points. "
            )

        elif difference < 0:

            direction_text = (
                f"Directional accuracy reached {accuracy:.2f}%, "
                f"falling below the majority-direction benchmark "
                f"of {majority:.2f}%. "
            )

        else:

            direction_text = (
                f"Directional accuracy reached {accuracy:.2f}%, "
                f"matching the majority-direction benchmark. "
            )

        st.write(
            price_text + direction_text +
            "These historical results do not establish "
            "reliable future market predictions."
        )

        # 4. FINAL ASSESSMENT

        st.markdown("**Final Assessment**")

        if optimized < baseline and accuracy > majority:

            assessment = (
                f"The optimized model outperformed both simple "
                f"benchmarks for {company} during the evaluated "
                f"historical period. These promising results "
                f"require further independent validation."
            )

        elif optimized < baseline:

            assessment = (
                "The optimized model demonstrated improved price "
                "estimation relative to the baseline, but reliable "
                "directional prediction has not been established."
            )

        elif accuracy > majority:

            assessment = (
                "The model demonstrated improved directional "
                "performance relative to the majority benchmark, "
                "but its price estimates did not outperform "
                "the simple closing-price baseline."
            )

        else:

            assessment = (
                "The optimization improved the original algorithm "
                "across the evaluated stocks. However, further "
                "independent validation is necessary before "
                "considering it a reliable financial forecasting tool."
            )

        st.write(assessment)

        st.caption(
            "Source: Experiment 5 - Historical research results."
        )

    else:
        st.subheader("Research Conclusion")
        st.write(
            f"{ticker or 'This stock'} was not included in "
            "our original six-stock experiment. The optimized "
            "model uses percentage returns and simpler decision "
            "trees to address limitations identified during "
            "our research."
        )
        st.write(
            "Current prediction metrics are available above, "
            "but stock-specific historical research conclusions "
            "are not available. Independent validation is "
            "necessary to establish reliable performance."
        )

    with st.expander(
        "View detailed experimental results",
        expanded=False
    ):

        st.markdown("**Cross-Stock Generalization**")

        a, b, c = st.columns(3)

        a.metric(
            "Beat original RF",
            f"{improved}/{len(df)}"
        )

        b.metric(
            "Beat price baseline",
            f"{int((df['Optimized_MAE'] < df['Baseline_MAE']).sum())}/{len(df)}"
        )

        c.metric(
            "Beat direction baseline",
            f"{int((df['Optimized_Accuracy'] > df['Majority_Accuracy']).sum())}/{len(df)}"
        )

        table = df[[
            "Stock",
            "Original_MAE",
            "Optimized_MAE",
            "Baseline_MAE",
            "MAE_Improvement_%"
        ]].rename(columns={
            "Original_MAE": "Original MAE",
            "Optimized_MAE": "Optimized MAE",
            "Baseline_MAE": "Baseline MAE",
            "MAE_Improvement_%": "Error Reduction (%)"
        })

        st.dataframe(
            table.round(2),
            hide_index=True,
            width="stretch"
        )

        st.markdown("**Optimization Methodology**")

        st.markdown("""
- Predicted percentage returns instead of absolute prices.
- Used four historical daily returns.
- Reduced maximum tree depth from 15 to 2.
- Applied chronological cross-validation.
- Evaluated the optimized model across six stocks.
""")

        st.markdown("**Research Limitations**")
        st.write(limitation)

        st.caption(
            "Retrospective research. Independent validation "
            "is required before claiming reliable predictive power."
        )


def show_model_details(model_key):
    import streamlit as st
    import pandas as pd
    import altair as alt

    def metric_value(value, prefix="", suffix=""):
        try:
            import math
            v = float(value)
            return f"{prefix}{v:,.2f}{suffix}" if math.isfinite(v) else "N/A"
        except (ValueError, TypeError):
            return "N/A"

    @st.dialog(MODEL_NAMES[model_key], width="large")
    def detail():
        description, equation, pipeline, config, limitation, filename = INFO[model_key]
        data = st.session_state.get("prediction_data") or {}
        ticker = st.session_state.get("analyzed_ticker")
        st.caption(f"{ticker} | Next trading day | Most recent completed analysis" if ticker and data else "Next trading day model | No analyzed stock yet")
        result = data.get("models", {}).get(model_key, {})
        if result:
            a, b, c = st.columns(3)
            a.metric("Predicted price", metric_value(result.get("predicted_price"), "$"))
            b.metric("Test MAE", metric_value(result.get("test_mae"), "$"))
            c.metric("Directional accuracy", metric_value(result.get("directional_accuracy"), suffix="%"))
            if result.get("baseline_test_mae") is not None:
                st.caption(
                    "Baseline MAE over the same test period: "
                    f"{metric_value(result['baseline_test_mae'], '$')}"
                )
            if data.get("target_date"):
                st.caption(f"Forecast target: {data['target_date']}")
        else:
            st.info("Select a stock and click Analyze Stock to populate model results.")

        if model_key == "Random Forest - Optimized":

            st.subheader("How the model works")

            st.write(
                "The model looks at how a stock's price has "
                "changed over the last four trading days. "
                "It uses many small decision trees to make "
                "individual predictions and combines their "
                "answers to estimate the next closing price. "
                "Keeping the trees simple helps prevent the "
                "model from memorizing past market behavior "
                "instead of learning useful patterns."
            )

            with st.expander("Technical explanation and equation", expanded=False):

                st.write(description)
                st.latex(equation)

                st.write(
                    "Predicting percentage returns instead of "
                    "absolute prices addresses the original "
                    "Random Forest's price extrapolation limitation."
                )

            with st.expander("Model architecture", expanded=False):

                st.markdown("**1. Input features**")

                cols = st.columns(4)

                for col, label in zip(
                    cols,
                    ["Day t-3", "Day t-2", "Day t-1", "Day t"]
                ):
                    col.metric(label, "Return")

                st.caption(
                    "Four previous daily percentage returns."
                )

                st.markdown("**2. Random Forest ensemble**")

                st.markdown("""
                - 100 regression trees.
                - Each tree learns from bootstrapped training samples.
                - Maximum depth of 2.
                - Each tree produces a numerical return prediction.
                """)

                st.write(
                    "Restricting tree depth helps reduce overfitting."
                )

                st.markdown("**3. Aggregate predictions**")

                st.latex(
                    r"\hat r_{t+1}=\frac{1}{100}\sum_{j=1}^{100}T_j(x_t)"
                )

                st.write(
                    "Average the predictions of all 100 trees."
                )

                st.markdown("**4. Convert to closing price**")

                st.latex(
                    r"\hat P_{t+1}=P_t(1+\hat r_{t+1})"
                )

                st.write(
                    "Convert the estimated return into "
                    "the predicted next-day stock price."
                )

            with st.expander("Training configuration", expanded=False):

                st.table(pd.DataFrame(
                    config.items(),
                    columns=["Setting", "Value"]
                ))

        else:
            st.subheader("How the model works")
            st.write(description)
            st.latex(equation)
            st.subheader("Model architecture")
            for i, step in enumerate(pipeline):
                if i:
                    st.markdown("↓")
                st.markdown(f"**{i+1}. {step}**")
            with st.expander("Training configuration", expanded=True):
                st.table(pd.DataFrame(config.items(), columns=["Setting", "Value"]))

        st.subheader("Actual vs. predicted prices")
        chart = pd.DataFrame(data.get("chart_data", []))
        if not chart.empty and {"Date", "Actual", model_key}.issubset(chart.columns):
            plot = chart[["Date", "Actual", model_key]].copy()
            plot["Date"] = pd.to_datetime(plot["Date"], errors="coerce")
            plot = plot.dropna(subset=["Date"]).melt("Date", var_name="Series", value_name="Price")
            fig = alt.Chart(plot).mark_line(strokeWidth=2.2).encode(
                x=alt.X("Date:T", title="Date"),
                y=alt.Y("Price:Q", title="Price ($)", scale=alt.Scale(zero=False)),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual", model_key], range=["#FFFFFF", "#D4B76A"])),
                tooltip=[alt.Tooltip("Date:T", format="%b %d, %Y"), "Series:N", alt.Tooltip("Price:Q", format="$.2f")],
            ).properties(height=300).configure_axis(
                labelFontSize=14,
                titleFontSize=16
            ).configure_legend(
                labelFontSize=14,
                titleFontSize=16,
                labelLimit=300
            ).add_params(
                # Drag to pan, Shift + scroll to zoom; plain scrolling scrolls the page.
                alt.selection_interval(bind="scales", zoom="wheel![event.shiftKey]")
            )
            st.altair_chart(fig, width="stretch")
            st.caption("Existing historical holdout results; no new training was requested.")
        elif model_key == "LSTM":
            st.info("The LSTM forecast and performance metrics are available. Its historical prediction series is not returned by the backend, and evaluation dates have not been aligned for a fair chart comparison.")
        else:
            st.info("Historical predictions are not available for the current analysis.")
        if model_key == "Random Forest - Optimized":
            render_optimization_results(ticker, limitation)
        else:
            st.subheader("Limitations")
            st.write(limitation)
        st.caption("Evaluation periods must be aligned for fair comparisons. These forecasts are experimental.")
        with st.expander("View implementation source"):
            path = Path(__file__).resolve().parent / filename
            if path.is_file():
                st.code(path.read_text(encoding="utf-8"), language="python")
                st.caption(f"Full local source file: {filename}")
            else:
                st.info(f"Source file {filename} was not found.")
        st.caption("Close this window using the X to return to your dashboard.")
    detail()


def install():
    folder = Path(__file__).resolve().parent
    dashboard = folder / "dashboard.py"
    if not dashboard.is_file():
        raise SystemExit("Place model_details.py in the same folder as dashboard.py first.")
    original = dashboard.read_bytes()
    source = original.decode("utf-8-sig")
    if "from model_details import render_model_buttons, show_model_details" in source:
        print("Model explorer already installed. No changes made.")
        return
    newline = "\r\n" if "\r\n" in source else "\n"
    src = source.replace("\r\n", "\n")
    compile(src, str(dashboard), "exec")
    old = '\n'.join('    st.write("' + label + '")' for label in MODEL_NAMES.values())
    header = 'st.title("Financial Market Prediction System")'
    if src.count(old) != 1 or src.count(header) != 1:
        raise SystemExit("Expected sidebar or header not found exactly once. No changes made. Please share your dashboard.py.")
    new = '    from model_details import render_model_buttons, show_model_details\n    selected_model = render_model_buttons()'
    patched = src.replace(old, new, 1).replace(header, 'if selected_model is not None:\n    show_model_details(selected_model)\n\n' + header, 1)
    compile(patched, str(dashboard), "exec")
    backup = folder / f"dashboard_before_model_explorer_{datetime.now():%Y%m%d_%H%M%S_%f}.py"
    backup.write_bytes(original)
    content = patched.replace("\n", newline).encode("utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8")
    temp = folder / "dashboard_model_explorer.tmp"
    temp.write_bytes(content)
    temp.replace(dashboard)
    print("SUCCESS: Model explorer installed. Python syntax verified.")
    print(f"Backup: {backup.name}")
    print("Return to the browser and click Rerun.")


if __name__ == "__main__":
    install()
