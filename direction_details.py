
import streamlit as st
import pandas as pd
import altair as alt

from pathlib import Path


MODELS = {
    "svm": "Support Vector Machine",
    "decision_tree": "Decision Tree",
    "xgboost": "XGBoost"
}

INFO = {
    "svm": {
        "description": (
            "SVM learns a boundary that separates historical "
            "examples of rising and falling stock prices. "
            "It uses recent market conditions to determine "
            "which side of that boundary a new observation "
            "belongs to."
        ),
        "equation": r"f(x)=w^Tx+b",
        "objective": r"\max(0,1-yf(x))",
        "technical": (
            "Our linear soft-margin SVM uses standardized "
            "features and hinge loss to learn a separating "
            "boundary. Its decision score is not a probability."
        ),
        "architecture": [
            "Nine historical market features",
            "Normalize using training statistics",
            "Learn the separating boundary",
            "Classify the next-day direction"
        ],
        "config": {
            "Algorithm": "Linear soft-margin SVM",
            "Regularization C": "1.0",
            "Learning rate": "0.1",
            "Iterations": "5000"
        }
    },
    "decision_tree": {
        "description": (
            "A Decision Tree learns a series of questions "
            "about historical market behavior. Each answer "
            "leads to another question until the model "
            "reaches a prediction about the next closing price."
        ),
        "equation": r"G=1-\sum_{k=1}^{K}p_k^2",
        "objective": r"\Delta G=G_p-\frac{n_L}{n}G_L-\frac{n_R}{n}G_R",
        "technical": (
            "The tree uses Gini impurity to evaluate candidate "
            "splits. It selects splits that improve class "
            "separation and stops according to its configured "
            "depth and sample limits."
        ),
        "architecture": [
            "Nine historical market features",
            "Find the best feature and splitting threshold",
            "Recursively construct decision branches",
            "Predict the majority class at a leaf"
        ],
        "config": {
            "Splitting criterion": "Gini",
            "Maximum depth": "5",
            "Minimum samples split": "2",
            "Minimum samples leaf": "1"
        }
    },
    "xgboost": {
        "description": (
            "Our XGBoost-style model builds multiple small "
            "decision trees sequentially. Each new tree "
            "attempts to correct errors made by the earlier "
            "trees. Their combined output determines the "
            "predicted stock direction."
        ),
        "equation": r"F_M(x)=F_0(x)+\eta\sum_{m=1}^{M}f_m(x)",
        "objective": r"P(y=1\mid x)=\frac{1}{1+e^{-F_M(x)}}",
        "technical": (
            "Our implementation uses second-order gradient "
            "boosting for binary classification. Gradients "
            "and Hessians guide tree construction, while "
            "regularization controls model complexity."
        ),
        "architecture": [
            "Nine historical market features",
            "Calculate gradients and Hessians",
            "Sequentially build 100 regression trees",
            "Combine tree outputs and classify direction"
        ],
        "config": {
            "Number of trees": "100",
            "Learning rate": "0.1",
            "Maximum depth": "3",
            "Lambda regularization": "1.0",
            "Gamma": "0.0",
            "Minimum child weight": "1.0"
        }
    }
}

RESEARCH = {
    "svm": (54.42, 50.94),
    "decision_tree": (48.98, 50.59),
    "xgboost": (47.62, 46.45)
}


def render_direction_buttons():

    selected = None

    for key, name in MODELS.items():

        if st.button(
            name,
            key=f"direction_model_{key}",
            width="stretch"
        ):
            selected = key

    return selected


def render_performance(result):

    st.subheader("Model Performance")

    labels = [
        "Training Accuracy",
        "Test Accuracy",
        "Majority Baseline"
    ]

    frame = pd.DataFrame({
        "Metric": labels,
        "Accuracy": [
            result["train_accuracy"],
            result["test_accuracy"],
            result["majority_baseline_accuracy"]
        ]
    })

    base = alt.Chart(frame).encode(
        y=alt.Y(
            "Metric:N",
            sort=labels,
            title=None,
            axis=alt.Axis(labelLimit=300)
        ),
        x=alt.X(
            "Accuracy:Q",
            title="Accuracy (%)",
            scale=alt.Scale(domain=[0, 115])
        )
    )

    bars = base.mark_bar(
        size=22,
        cornerRadiusEnd=4
    ).encode(
        color=alt.Color(
            "Metric:N",
            scale=alt.Scale(
                domain=labels,
                range=["#B9913D", "#EFDA9E", "#888888"]
            ),
            legend=None
        )
    )

    values = base.mark_text(
        align="left",
        dx=8,
        fontSize=16,
        color="#FFFFFF"
    ).encode(
        text=alt.Text("Accuracy:Q", format=".2f")
    )

    st.altair_chart(
        (bars + values)
        .properties(height=180)
        .configure_view(stroke=None)
        .configure_axis(
            labelFontSize=16,
            titleFontSize=17
        ),
        width="stretch"
    )

    with st.expander("Confusion matrix", expanded=False):

        matrix = pd.DataFrame(
            result["confusion_matrix"],
            index=["Actual DOWN / FLAT", "Actual UP"],
            columns=["Predicted DOWN / FLAT", "Predicted UP"]
        )

        st.table(matrix)

        st.caption(
            "Rows represent actual outcomes. "
            "Columns represent predicted outcomes. "
            "The diagonal contains correct predictions."
        )


def render_conclusion(result):

    st.subheader("Research Conclusion")

    accuracy = result["test_accuracy"]
    balanced = result["balanced_accuracy"]
    baseline = result["majority_baseline_accuracy"]
    balanced_base = result[
        "majority_baseline_balanced_accuracy"
    ]

    gap = result["train_accuracy"] - accuracy
    gain = accuracy - baseline
    balanced_gain = balanced - balanced_base

    ticker = result["ticker"]
    name = MODELS[result["model"]]

    st.markdown("**Predictive Performance**")

    if gain > 0:

        st.write(
            f"For {ticker}, {name} achieved a testing "
            f"accuracy of {accuracy:.2f}%, outperforming "
            f"the majority-class benchmark by "
            f"{gain:.2f} percentage points."
        )

    elif gain < 0:

        st.write(
            f"For {ticker}, {name} achieved a testing "
            f"accuracy of {accuracy:.2f}%, falling below "
            f"the majority-class benchmark by "
            f"{abs(gain):.2f} percentage points."
        )

    else:

        st.write(
            "The model matched the majority-class "
            "benchmark on the historical test period."
        )

    st.markdown("**Generalization and Overfitting**")

    if gap >= 10:

        st.write(
            f"Training accuracy exceeded testing accuracy "
            f"by {gap:.2f} percentage points. This large "
            "difference suggests that the model learned "
            "training-specific patterns that did not "
            "generalize well to unseen market observations."
        )

    else:

        st.write(
            "The difference between training and testing "
            f"accuracy was {gap:.2f} percentage points "
            "(training minus testing). This comparison "
            "alone does not establish reliable generalization."
        )

    st.markdown("**Predictive Limitations**")

    st.write(
        f"Balanced accuracy was {balanced:.2f}%, "
        f"compared with {balanced_base:.2f}% for the "
        "majority-class benchmark. Balanced accuracy "
        "evaluates performance across both rising and "
        "non-rising price observations."
    )

    matrix = result["confusion_matrix"]

    total = sum(sum(row) for row in matrix)
    up_count = matrix[0][1] + matrix[1][1]

    if total > 0:

        up_rate = up_count / total

        if up_rate >= 0.90:

            st.write(
                "The model classified almost all testing "
                "observations as UP, indicating a strong "
                "preference for one prediction class."
            )

        elif up_rate <= 0.10:

            st.write(
                "The model classified almost all testing "
                "observations as DOWN or unchanged, "
                "indicating a strong class preference."
            )

    st.markdown("**Final Assessment**")

    if gain > 0 and balanced_gain > 0:

        st.write(
            "The model exceeded both reported majority-class "
            "metrics during this historical evaluation. "
            "Independent validation is still required to "
            "establish reliable predictive performance."
        )

    else:

        st.write(
            "The model did not outperform both majority-class "
            "benchmark metrics. The results highlight the "
            "difficulty of predicting short-term stock "
            "direction using historical market features."
        )

    st.caption(
        "Historical holdout evaluation, not a guaranteed "
        "future outcome or trading recommendation."
    )


def show_direction_details(model_key, api_get):

    @st.dialog(MODELS[model_key], width="large")
    def detail():

        with st.container(key="direction_dialog"):

            st.markdown("""
            <style>

            .st-key-direction_dialog
            [data-testid="stMarkdownContainer"]
            p:not([data-testid="stMetric"] *),

            .st-key-direction_dialog
            [data-testid="stMarkdownContainer"] li {
                font-size:18px !important;
                line-height:1.65 !important;
            }

            .st-key-direction_dialog
            [data-testid="stMetricValue"] * {
                font-size:32px !important;
                font-weight:700 !important;
            }

            .st-key-direction_dialog
            [data-testid="stCaptionContainer"] p {
                font-size:15px !important;
            }

            .st-key-direction_dialog .katex {
                color:#E5C77B !important;
                font-size:1.5rem !important;
            }

            </style>
            """, unsafe_allow_html=True)

            render_content(model_key, api_get)

    detail()


def render_content(model_key, api_get):

    info = INFO[model_key]

    ticker = st.session_state.get("analyzed_ticker")

    st.caption(
        f"{ticker or 'No analyzed stock'} | "
        "Next trading day classification"
    )

    result = None

    if ticker:

        cache_key = f"direction_result_{ticker}_{model_key}"

        if st.button(
            f"Analyze {ticker}",
            key=f"run_{cache_key}",
            width="stretch"
        ):

            with st.spinner("Running original classifier..."):

                try:

                    response = api_get(
                        f"/direction/{ticker}/{model_key}"
                    )

                    if (
                        response.get("ticker") != ticker
                        or response.get("model") != model_key
                    ):
                        raise ValueError("Unexpected API response.")

                    st.session_state[cache_key] = response

                except Exception as error:

                    st.session_state.pop(cache_key, None)
                    st.error(f"Analysis unavailable: {error}")

        result = st.session_state.get(cache_key)

    else:

        st.info("Analyze a stock in the main dashboard first.")

    if result:

        st.caption(
            f"Forecast origin: {result['as_of']}"
        )

        a, b, c = st.columns(3)

        direction = result["prediction"]

        a.metric(
            "Predicted direction",
            "UP" if direction == "UP" else "DOWN / FLAT"
        )

        b.metric(
            "Test accuracy",
            f"{result['test_accuracy']:.2f}%"
        )

        c.metric(
            "Balanced accuracy",
            f"{result['balanced_accuracy']:.2f}%"
        )

        st.caption(
            "UP means a higher closing price. DOWN / FLAT "
            "means a lower or unchanged closing price."
        )

    st.subheader("How the model works")
    st.write(info["description"])

    with st.expander(
        "Technical explanation and equations",
        expanded=False
    ):

        st.write(info["technical"])
        st.latex(info["equation"])
        st.latex(info["objective"])


    with st.expander("Model architecture", expanded=False):

        architecture = {

            "svm": [
                (
                    "Observe historical market behavior",
                    "The model examines past market conditions "
                    "associated with rising and falling stock prices."
                ),
                (
                    "Put information on a comparable scale",
                    "Different measurements, such as trading volume "
                    "and percentage returns, are standardized so "
                    "their numerical scales do not unfairly "
                    "influence the model."
                ),
                (
                    "Learn a separation boundary",
                    "The algorithm searches for a boundary that "
                    "separates rising and non-rising price "
                    "observations as effectively as possible, "
                    "while allowing for some mistakes."
                ),
                (
                    "Classify new market conditions",
                    "The latest market information is compared "
                    "with the learned boundary to predict "
                    "the next trading day's direction."
                )
            ],

            "decision_tree": [
                (
                    "Examine historical observations",
                    "The algorithm studies previous market "
                    "conditions and whether stock prices "
                    "subsequently increased or decreased."
                ),
                (
                    "Discover useful questions",
                    "The model searches for questions about "
                    "the data that help distinguish rising "
                    "prices from falling or unchanged prices."
                ),
                (
                    "Build a decision-making path",
                    "Each answer leads to another question, "
                    "creating a sequence of decisions learned "
                    "from historical examples."
                ),
                (
                    "Reach a final prediction",
                    "Once the model reaches the end of a branch, "
                    "it predicts the direction using historical "
                    "outcomes associated with that branch."
                )
            ],

            "xgboost": [
                (
                    "Observe historical market behavior",
                    "The model examines past price changes, "
                    "trading volume and market fluctuations "
                    "to identify potentially useful patterns."
                ),
                (
                    "Make an initial prediction",
                    "The algorithm starts with a neutral "
                    "prediction and compares it with what "
                    "actually happened in the historical data."
                ),
                (
                    "Learn from previous mistakes",
                    "Each new decision tree focuses on improving "
                    "the predictions made by previous trees. "
                    "This process is repeated 100 times "
                    "during training."
                ),
                (
                    "Combine what the trees have learned",
                    "The contributions from all the trees "
                    "are combined to produce a final prediction "
                    "of whether the stock will rise or fall."
                )
            ]
        }

        concepts = {
            "svm": (
                "SVM attempts to draw the best dividing "
                "line between two groups of observations."
            ),
            "decision_tree": (
                "A Decision Tree works like an intelligent "
                "questionnaire that learns which questions to ask."
            ),
            "xgboost": (
                "XGBoost works like a student who reviews "
                "their mistakes after every practice test "
                "and gradually improves their understanding."
            )
        }

        for number, (title, explanation) in enumerate(
            architecture[model_key], start=1
        ):

            st.markdown(f"**{number}. {title}**")
            st.write(explanation)

            if number == 3:
                render_architecture_diagram(model_key)

        st.divider()

        st.markdown("**Key Concept**")
        st.write(concepts[model_key])

        st.markdown("**What information does the model use?**")

        st.markdown("""
- **Price momentum:** Recent changes in stock prices.
- **Market trends:** How prices compare with recent averages.
- **Volatility:** How intensely the stock price fluctuates.
- **Trading activity:** Whether trading volume is unusually high or low.
- **Daily price behavior:** How the price moves within a trading session.
""")

        st.caption(
            "These five categories represent the nine "
            "original numerical input features."
        )

    with st.expander("Training configuration", expanded=False):

        config = {
            "Historical data": "3 years",
            "Input features": "9",
            "Training / testing": "80% / 20%",
            "Split": "Chronological with one-row gap",
            "Forecast horizon": "1 trading session",
            **info["config"]
        }

        st.table(
            pd.DataFrame(
                config.items(),
                columns=["Setting", "Value"]
            )
        )

        if result:

            st.write(
                f"Training: {result['training_start']} "
                f"to {result['training_end']} "
                f"({result['training_samples']} samples)"
            )

            st.write(
                f"Testing: {result['testing_start']} "
                f"to {result['testing_end']} "
                f"({result['testing_samples']} samples)"
            )

            st.caption(
                "The forecast uses the model fitted on "
                "the original training portion. The holdout "
                "observations are not used to refit it."
            )

    if result:

        render_performance(result)
        render_conclusion(result)

    with st.expander(
        "Original historical research results",
        expanded=False
    ):

        st.caption("AAPL - Frozen original research dataset")

        accuracy, balanced = RESEARCH[model_key]

        a, b = st.columns(2)

        a.metric("Original accuracy", f"{accuracy:.2f}%")
        b.metric("Original balanced accuracy", f"{balanced:.2f}%")

        st.write(
            "These saved results describe our original "
            "research dataset, not the current evaluation. "
            "Results may differ when historical market "
            "data is refreshed."
        )

    with st.expander(
        "View original implementation source",
        expanded=False
    ):

        folder = (
            Path(__file__).resolve().parent
            / "direction_original"
            / model_key
        )

        for file in sorted(folder.glob("*.py")):

            if file.name != "__init__.py":

                st.markdown(f"**{file.name}**")

                st.code(
                    file.read_text(encoding="utf-8-sig"),
                    language="python"
                )



# ARCHITECTURE_DIAGRAMS_V1

def render_architecture_diagram(model_key):

    def box(x, y, w, h, label,
            fill="#211D14", border="#D4B76A",
            color="#E5C77B"):

        return (
            f'<rect x="{x}" y="{y}" width="{w}" '
            f'height="{h}" rx="8" fill="{fill}" '
            f'stroke="{border}" stroke-width="1.5"/>'
            f'<text x="{x+w/2}" y="{y+h/2+5}" '
            f'text-anchor="middle" font-size="15" '
            f'fill="{color}">{label}</text>'
        )

    def text(x, y, label, color="#DDDDDD", size=14):

        return (
            f'<text x="{x}" y="{y}" '
            f'text-anchor="middle" font-size="{size}" '
            f'fill="{color}">{label}</text>'
        )

    def line(x1, y1, x2, y2):

        return (
            f'<line x1="{x1}" y1="{y1}" '
            f'x2="{x2}" y2="{y2}" '
            f'stroke="#D4B76A" stroke-width="2"/>'
        )

    def circle(x, y, color, radius=7):

        return (
            f'<circle cx="{x}" cy="{y}" '
            f'r="{radius}" fill="{color}"/>'
        )

    def arrow(x, y1, y2):

        return (
            line(x, y1, x, y2-8)
            + f'<path d="M{x-5} {y2-8} '
            f'L{x} {y2} L{x+5} {y2-8}" '
            'fill="none" stroke="#D4B76A" '
            'stroke-width="2"/>'
        )

    parts = []

    if model_key == "svm":

        height = 370

        parts.append(
            text(350, 30, "Learning a Separation Boundary",
                 "#E5C77B", 22)
        )

        parts.append(
            '<rect x="60" y="50" width="580" '
            'height="265" rx="10" fill="#141414"/>'
        )

        for shift in [-60, 0, 60]:

            dash = (
                'stroke-dasharray="8 6"'
                if shift != 0 else ""
            )

            parts.append(
                f'<line x1="{225+shift}" y1="300" '
                f'x2="{465+shift}" y2="65" '
                f'stroke="#D4B76A" '
                f'stroke-width="{3 if shift == 0 else 1}" '
                f'{dash}/>'
            )

        rising = [
            (100, 95), (150, 70), (180, 120),
            (240, 85), (120, 210), (210, 190),
            (290, 110), (160, 270), (420, 230)
        ]

        falling = [
            (390, 280), (500, 260), (565, 130),
            (480, 180), (600, 220), (530, 90),
            (340, 280), (300, 165)
        ]

        for x, y in rising:
            parts.append(circle(x, y, "#78BFA0"))

        for x, y in falling:
            parts.append(circle(x, y, "#D77B7B"))

        parts.append(circle(105, 345, "#78BFA0"))
        parts.append(text(180, 350, "Rising prices"))

        parts.append(circle(295, 345, "#D77B7B"))
        parts.append(text(380, 350, "Non-rising prices"))

        parts.append(line(490, 345, 525, 345))
        parts.append(text(580, 350, "Boundary"))

    elif model_key == "decision_tree":

        height = 350

        parts.append(
            text(350, 30, "Learning Through Questions",
                 "#E5C77B", 22)
        )

        parts.extend([
            line(350, 100, 175, 150),
            line(350, 100, 525, 150),

            line(175, 200, 87, 270),
            line(175, 200, 262, 270),
            line(525, 200, 437, 270),
            line(525, 200, 612, 270),

            box(220, 50, 260, 50,
                "Is trading volume high?"),

            box(40, 150, 270, 50,
                "Has the price risen?"),

            box(390, 150, 270, 50,
                "Is volatility high?"),

            text(235, 120, "Yes"),
            text(465, 120, "No"),

            text(115, 230, "Yes"),
            text(240, 230, "No"),
            text(460, 230, "Yes"),
            text(590, 230, "No")
        ])

        leaves = [
            (12, "UP", "#244532", "#78BFA0"),
            (187, "DOWN / FLAT", "#492929", "#D77B7B"),
            (362, "DOWN / FLAT", "#492929", "#D77B7B"),
            (537, "UP", "#244532", "#78BFA0")
        ]

        for x, label, fill, border in leaves:

            parts.append(
                box(x, 270, 150, 50, label,
                    fill, border, "#FFFFFF")
            )

    else:

        height = 510

        parts.append(
            text(350, 30,
                 "Learning From Previous Mistakes",
                 "#E5C77B", 22)
        )

        parts.append(
            box(190, 50, 320, 48,
                "Initial neutral prediction")
        )

        parts.append(arrow(350, 98, 130))

        trees = [
            (130, "Tree 1: Learn from initial errors"),
            (220, "Tree 2: Improve the predictions"),
            (340, "Tree 100: Final adjustment")
        ]

        for y, label in trees:

            parts.append(
                box(160, y, 380, 50, label)
            )

            cx = 100

            for x1, y1, x2, y2 in [
                (cx,y+5,cx-18,y+23),
                (cx,y+5,cx+18,y+23),
                (cx-18,y+23,cx-28,y+44),
                (cx-18,y+23,cx-8,y+44),
                (cx+18,y+23,cx+8,y+44),
                (cx+18,y+23,cx+28,y+44)
            ]:

                parts.append(line(x1,y1,x2,y2))

            for x, dy in [
                (cx,5),
                (cx-18,23), (cx+18,23),
                (cx-28,44), (cx-8,44),
                (cx+8,44), (cx+28,44)
            ]:

                parts.append(
                    circle(x, y+dy, "#D4B76A", 4)
                )

        parts.extend([
            arrow(350, 180, 220),
            arrow(350, 270, 295),
            text(350, 315, ". . .", "#E5C77B", 22),
            arrow(350, 320, 340),
            arrow(350, 390, 435),

            box(145, 435, 410, 55,
                "Final prediction: UP or DOWN / FLAT",
                "#D4B76A", "#E5C77B", "#111111")
        ])

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="700" height="{height}" '
        f'viewBox="0 0 700 {height}" '
        f'font-family="Arial, sans-serif">'
        f'<rect width="700" height="{height}" '
        f'rx="12" fill="#101010" '
        f'stroke="#786437"/>'
        + "".join(parts)
        + "</svg>"
    )

    st.image(svg, width=700)

    st.caption(
        "Conceptual illustration of the learning process, "
        "not an extracted visualization of the trained model."
    )

