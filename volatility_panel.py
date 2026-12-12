
import streamlit as st
import pandas as pd
import altair as alt


GOLD = "#D4B76A"

MODEL_NAMES = [
    "Fixed Logistic Regression",
    "Expanding Logistic Regression"
]


def render_research(ticker):

    st.subheader("Historical Research Results")

    st.caption(
        "AAPL - Experiments 8 and 9 | "
        "Historical balanced accuracy"
    )

    if ticker != "AAPL":
        st.info(
            "The historical results below refer to Apple. "
            "They do not represent the tested accuracy "
            f"of the models for {ticker}."
        )

    research = pd.DataFrame({
        "Model": [
            "Majority Baseline",
            "Historical Volatility Baseline",
            "Fixed Logistic Regression",
            "Expanding Logistic Regression"
        ],
        "Accuracy": [50.00, 55.21, 57.15, 57.81]
    })

    labels = research["Model"].tolist()

    base = alt.Chart(research).encode(
        y=alt.Y(
            "Model:N",
            sort=labels,
            title=None,
            axis=alt.Axis(
                labelFontSize=16,
                labelLimit=300
            )
        ),
        x=alt.X(
            "Accuracy:Q",
            title="Balanced Accuracy (%)",
            scale=alt.Scale(domain=[0, 100])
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
                range=[
                    "#777777",
                    "#AAAAAA",
                    "#B9913D",
                    "#EFDA9E"
                ]
            ),
            legend=None
        ),
        tooltip=[
            "Model:N",
            alt.Tooltip("Accuracy:Q", format=".2f")
        ]
    )

    values = base.mark_text(
        align="left",
        dx=7,
        fontSize=16,
        color="#FFFFFF"
    ).encode(
        text=alt.Text("Accuracy:Q", format=".2f")
    )

    st.altair_chart(
        (bars + values)
        .properties(height=230)
        .configure_view(stroke=None)
        .configure_axis(
            labelFontSize=16,
            titleFontSize=18
        ),
        width="stretch"
    )

    a, b = st.columns(2)

    a.metric(
        "Gain over majority baseline",
        "+7.81 pp"
    )

    b.metric(
        "Gain over volatility baseline",
        "+2.60 pp"
    )

    st.caption(
        "Percentage-point improvements for the "
        "expanding model on the historical AAPL test set."
    )

    st.subheader("Research Conclusion")

    st.markdown("**Performance Improvement**")

    st.write(
        "Predicting price fluctuations rather than price "
        "direction produced modest but useful historical "
        "results for Apple. Both Logistic Regression models "
        "outperformed the simple volatility benchmarks "
        "on the full historical test set."
    )

    st.markdown("**Model Adaptation and Reliability**")

    st.write(
        "The expanding training strategy incorporates "
        "new historical observations each month. "
        "It achieved slightly better balanced accuracy "
        "than the fixed model, while shorter rolling "
        "training windows generally performed worse."
    )

    st.markdown("**Predictive Limitations**")

    st.write(
        "The expanding model improved balanced accuracy "
        "by only 0.66 percentage points relative to "
        "the fixed model. This advantage did not persist "
        "when evaluated using non-overlapping forecast "
        "periods. The historical performance improvements "
        "are therefore modest."
    )

    st.markdown("**Final Assessment**")

    st.write(
        "Volatility forecasting offers a complementary "
        "perspective to closing-price prediction. "
        "The results demonstrate potential for identifying "
        "larger market fluctuations, but independent "
        "validation is required before establishing "
        "reliable predictive performance."
    )

    with st.expander(
        "View detailed experimental results",
        expanded=False
    ):

        st.markdown("**Experiment 8 - Model Comparison**")

        st.dataframe(
            pd.DataFrame({
                "Model": [
                    "Majority Baseline",
                    "Volatility Baseline 5D",
                    "Volatility Baseline 20D",
                    "Logistic Regression",
                    "Random Forest",
                    "SVM"
                ],
                "Accuracy (%)": [
                    54.56, 54.01, 54.28,
                    58.15, 56.22, 57.04
                ],
                "Balanced Accuracy (%)": [
                    50.00, 53.66, 55.21,
                    57.15, 55.20, 55.83
                ]
            }),
            hide_index=True,
            width="stretch"
        )

        st.markdown("**Experiment 9 - Adaptive Training**")

        st.dataframe(
            pd.DataFrame({
                "Strategy": [
                    "Fixed LR",
                    "Expanding LR",
                    "Rolling 6 Months",
                    "Rolling 1 Year",
                    "Rolling 2 Years",
                    "Rolling 3 Years"
                ],
                "Balanced Accuracy (%)": [
                    57.15, 57.81, 51.58,
                    52.79, 54.03, 55.88
                ],
                "Non-overlapping Balanced Accuracy (%)": [
                    56.26, 56.05, 47.92,
                    52.43, 52.00, 56.37
                ]
            }),
            hide_index=True,
            width="stretch"
        )

        st.markdown("**Evaluation Methodology**")

        st.write(
            "Historical AAPL data from 2016 onward. "
            "Initial training cutoff: January 1, 2024. "
            "Chronological testing and a five-session "
            "forecast horizon were used. Only completed "
            "target observations were included in training."
        )

        st.caption(
            "Saved historical findings from our completed "
            "experiments. No additional experiments "
            "are performed by this panel."
        )


def _render_volatility_content(ticker, api_get, in_tab=False):

    ticker = str(ticker).upper()

    # Inside its own dashboard tab the section needs no divider or
    # show/hide toggle.
    if not in_tab:
        st.divider()

    st.subheader("Volatility & Risk Analysis")

    st.caption(
        "Five-day market fluctuation forecasting | "
        "Fixed and Expanding Logistic Regression"
    )

    if not in_tab and not st.toggle(
        "Show Volatility & Risk Analysis",
        value=False,
        key="show_volatility_panel"
    ):
        return

    cache_key = f"volatility_result_{ticker}"

    if st.button(
        f"Analyze Volatility - {ticker}",
        key="run_volatility_analysis",
        width="stretch"
    ):

        with st.spinner(
            f"Analyzing volatility for {ticker}..."
        ):

            try:

                forecast = api_get(
                    f"/volatility/{ticker}"
                )

                if forecast.get("ticker") != ticker:
                    raise ValueError(
                        "Unexpected ticker in API response."
                    )

                st.session_state[cache_key] = forecast

            except Exception as error:

                st.session_state.pop(cache_key, None)

                st.error(
                    f"Volatility analysis unavailable: {error}"
                )

    forecast = st.session_state.get(cache_key)

    if forecast:

        st.caption(
            f"{ticker} | As of {forecast['as_of']} | "
            "Next 5 trading sessions"
        )

        columns = st.columns(2)

        for col, name in zip(columns, MODEL_NAMES):

            model = forecast["models"][name]

            with col:

                with st.container(border=True):

                    st.markdown(f"**{name}**")

                    st.metric(
                        "Forecast",
                        model["prediction"]
                    )

                    probability = model[
                        "high_volatility_probability"
                    ]

                    st.metric(
                        "Estimated high-volatility probability",
                        f"{probability:.2f}%"
                    )

                    progress = max(
                        0.0, min(100.0, float(probability))
                    )

                    st.markdown(
                        f'<div style="background:#252525;'
                        f'height:10px;border-radius:8px;'
                        f'overflow:hidden;">'
                        f'<div style="width:{progress}%;'
                        f'height:100%;border-radius:8px;'
                        f'background:linear-gradient(90deg,'
                        f'#B9913D,#EFDA9E);"></div></div>',
                        unsafe_allow_html=True
                    )

                    st.caption(
                        f"Training samples: "
                        f"{model['training_samples']:,}"
                    )

        a, b = st.columns(2)

        a.metric(
            "Historical volatility threshold",
            f"{forecast['volatility_threshold_percent']:.4f}%"
        )

        b.metric(
            "Recent five-day volatility",
            f"{forecast['recent_volatility_percent']:.4f}%"
        )

        st.caption(
            "Both volatility values are expressed as "
            "daily RMS percentage returns."
        )

        fixed = forecast["models"][
            MODEL_NAMES[0]
        ]["prediction"]

        expanding = forecast["models"][
            MODEL_NAMES[1]
        ]["prediction"]

        st.subheader("Forecast Interpretation")

        threshold = float(
            forecast["volatility_threshold_percent"]
        )

        recent = float(
            forecast["recent_volatility_percent"]
        )

        names = {
            "AAPL": "Apple",
            "MSFT": "Microsoft",
            "NVDA": "NVIDIA",
            "TSLA": "Tesla",
            "AMZN": "Amazon",
            "GOOGL": "Alphabet"
        }

        company = names.get(ticker, ticker)

        # CURRENT MARKET CONDITIONS

        st.markdown("**Current Market Conditions**")

        if threshold > 0:

            ratio = recent / threshold

            if ratio > 1:

                conditions = (
                    f"{company}'s recent volatility is approximately "
                    f"{ratio:.2f} times its historical threshold, "
                    "indicating larger recent price fluctuations "
                    "relative to its historical benchmark."
                )

            elif ratio < 1:

                conditions = (
                    f"{company}'s recent volatility is "
                    f"{ratio * 100:.1f}% of its historical threshold, "
                    "indicating relatively smaller recent "
                    "price fluctuations."
                )

            else:

                conditions = (
                    f"{company}'s recent volatility is "
                    "equal to its historical threshold."
                )

        else:

            ratio = None

            conditions = (
                "The historical volatility ratio "
                "could not be calculated."
            )

        st.write(conditions)

        # MODEL AGREEMENT

        st.markdown("**Model Agreement**")

        if fixed == expanding:

            if fixed == "High Volatility":

                agreement = (
                    "Both Logistic Regression models anticipate "
                    "high volatility over the next five trading "
                    "sessions, despite their different "
                    "training periods."
                )

            else:

                agreement = (
                    "Both Logistic Regression models anticipate "
                    "low volatility over the next five trading "
                    "sessions, despite their different "
                    "training periods."
                )

        else:

            agreement = (
                "The two models disagree about upcoming "
                "volatility. The fixed model predicts "
                f"{fixed.lower()}, while the expanding "
                f"model predicts {expanding.lower()}. "
                "Their different training periods produce "
                "different assessments of market conditions."
            )

        st.write(agreement)

        # RISK ASSESSMENT

        st.markdown("**Risk Assessment**")

        if fixed != expanding:

            risk = (
                "The disagreement indicates uncertainty "
                "between the models. Neither classification "
                "should be treated as a guaranteed outcome."
            )

        elif fixed == "High Volatility":

            risk = (
                "Larger price movements may occur in either "
                "direction. High volatility does not necessarily "
                "indicate falling stock prices."
            )

        else:

            risk = (
                "The models anticipate relatively smaller "
                "price fluctuations. However, low volatility "
                "does not eliminate the possibility "
                "of unexpected market movements."
            )

        probabilities = [
            float(model["high_volatility_probability"])
            for model in forecast["models"].values()
        ]

        if any(p >= 95 or p <= 5 for p in probabilities):

            risk += (
                " The extreme estimated probabilities "
                "should be interpreted cautiously."
            )

        if ratio is not None and ratio >= 3:

            risk += (
                " Unusually large historical price movements "
                "should be independently verified."
            )

        st.write(risk)

        st.caption(
            "Model-based estimates, not guaranteed outcomes "
            "or trading recommendations."
        )

    else:

        st.info(
            "Select Analyze Volatility to generate "
            f"a five-day forecast for {ticker}."
        )

    st.subheader("How the models work")

    st.write(
        "Instead of predicting whether a stock will rise "
        "or fall, these models look at recent price changes, "
        "trading volume and market fluctuations to estimate "
        "whether the stock is likely to experience larger "
        "or smaller price movements over the next five "
        "trading days. The fixed model learns from an "
        "unchanging historical period, while the expanding "
        "model incorporates additional observations each month."
    )

    with st.expander(
        "Technical explanation and equations",
        expanded=False
    ):

        st.markdown("**Future Volatility Target**")

        st.latex(
            r"v_{t,5}=\sqrt{\frac{1}{5}"
            r"\sum_{i=1}^{5}"
            r"\left(\ln\frac{P_{t+i}}{P_{t+i-1}}\right)^2}"
        )

        st.write(
            "Future volatility is compared with the median "
            "volatility established from the initial "
            "historical training period."
        )

        st.latex(
            r"y_t=\mathbb{1}(v_{t,5}>\tau)"
        )

        st.markdown("**Logistic Regression Probability**")

        st.latex(
            r"P(y_t=1\mid x_t)"
            r"=\frac{1}{1+e^{-(w^Tx_t+b)}}"
        )

        st.write(
            "The output estimates the probability of "
            "future volatility exceeding the historical "
            "threshold."
        )

    with st.expander(
        "Model architecture",
        expanded=False
    ):

        st.markdown("**1. Historical input features**")

        st.markdown("""
- Daily, weekly and monthly price returns.
- Five-day and twenty-day moving-average ratios.
- Historical twenty-day return standard deviation.
- Relative trading volume.
- Daily trading range.
- Open-to-close return.
- Five-day and twenty-day realized volatility.
""")

        st.markdown("**2. Feature standardization**")

        st.write(
            "StandardScaler normalizes the eleven "
            "input features using training data."
        )

        st.markdown("**3. Logistic Regression**")

        st.write(
            "The model combines the standardized "
            "features to estimate the probability "
            "of high volatility."
        )

        st.markdown("**4. Classification output**")

        st.write(
            "A probability above 50% produces a "
            "high-volatility classification."
        )

    with st.expander(
        "Training configuration",
        expanded=False
    ):

        st.table(
            pd.DataFrame({
                "Setting": [
                    "Algorithm",
                    "Input features",
                    "Forecast horizon",
                    "Initial training cutoff",
                    "Fixed strategy",
                    "Expanding strategy",
                    "Decision threshold",
                    "Maximum iterations"
                ],
                "Value": [
                    "Logistic Regression",
                    "11",
                    "5 trading days",
                    "January 1, 2024",
                    "Unchanging historical window",
                    "Monthly expanding window",
                    "50% probability",
                    "1000"
                ]
            })
        )

        if forecast:

            st.markdown("**Current Training Periods**")

            for name in MODEL_NAMES:

                model = forecast["models"][name]

                st.write(
                    f"{name}: "
                    f"{model['training_start']} to "
                    f"{model['training_end']} "
                    f"({model['training_samples']:,} samples)"
                )

    render_research(ticker)

    with st.expander(
        "View implementation source",
        expanded=False
    ):

        from pathlib import Path

        source = (
            Path(__file__).resolve().parent
            / "volatility_model.py"
        )

        st.code(
            source.read_text(encoding="utf-8-sig"),
            language="python"
        )



# VOLATILITY_PRESENTATION_V2

def render_volatility_panel(ticker, api_get, in_tab=False):

    with st.container(key="volatility_panel"):

        st.markdown("""
        <style>

        /* Larger paragraphs and bullet points */

        .st-key-volatility_panel
        [data-testid="stMarkdownContainer"] p:not([data-testid="stMetric"] *),

        .st-key-volatility_panel
        [data-testid="stMarkdownContainer"] li {

            font-size: 18px !important;
            line-height: 1.75 !important;
        }

        /* Captions */

        .st-key-volatility_panel
        [data-testid="stCaptionContainer"] p {

            font-size: 15px !important;
            line-height: 1.5 !important;
        }

        /* Larger expandable section labels */

        .st-key-volatility_panel
        [data-testid="stExpander"] summary p {

            font-size: 17px !important;
        }

        /* Gold mathematical equations */

        .st-key-volatility_panel .katex {

            color: #E5C77B !important;
            font-size: 1.5rem !important;
        }

        .st-key-volatility_panel .katex-display {

            background: rgba(212,183,106,0.05);
            border: 1px solid #B9913D;
            border-radius: 10px;
            padding: 22px;
            margin: 20px 0;
            overflow-x: auto;
        }

        /* Gold probability bars */

        .st-key-volatility_panel
        .stProgress > div > div > div > div {

            background: linear-gradient(
                90deg, #B9913D, #EFDA9E
            ) !important;
        }

        .st-key-volatility_panel
        [data-baseweb="progress-bar"] > div > div {

            background-color: #D4B76A !important;
        }

        
        /* VOLATILITY_METRIC_FIX */

        .st-key-volatility_panel
        [data-testid="stMetricValue"],

        .st-key-volatility_panel
        [data-testid="stMetricValue"] * {

            font-size: 32px !important;
            font-weight: 700 !important;
            line-height: 1.3 !important;
        }

        .st-key-volatility_panel
        [data-testid="stMetricLabel"] p {

            font-size: 16px !important;
            line-height: 1.4 !important;
        }


        /* VOLATILITY_FONT_FINAL */

        .st-key-volatility_panel
        [data-testid="stMetric"]
        [data-testid="stMetricValue"],

        .st-key-volatility_panel
        [data-testid="stMetric"]
        [data-testid="stMetricValue"] *,

        .st-key-volatility_panel
        [data-testid="stMetric"]
        [data-testid="stMetricValue"] p {

            font-size: 32px !important;
            font-weight: 700 !important;
            line-height: 1.3 !important;
        }

        .st-key-volatility_panel
        [data-testid="stMetric"]
        [data-testid="stMetricLabel"] p {

            font-size: 16px !important;
        }

</style>
        """, unsafe_allow_html=True)

        _render_volatility_content(ticker, api_get, in_tab)

