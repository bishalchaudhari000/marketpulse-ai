
# Models that vote on the trading signal.
#
# The plain "Random Forest" is left out on purpose. It predicts price
# levels and cannot extrapolate beyond its training range, so once the
# price rises above that range it predicts "down" almost every time (its
# forecast flattens out; see the Actual vs. Predicted chart). Letting it
# vote turned a known limitation into false "agreement". The optimized
# Random Forest predicts returns instead, which avoids that problem.
SIGNAL_MODELS = [
    "Linear Regression",
    "Random Forest - Optimized",
    "LSTM"
]


def calculate_signal(models, latest_close):
    buy_weight = 0.0
    sell_weight = 0.0

    for name in SIGNAL_MODELS:
        result = models.get(name)

        # Skip a model that did not produce a forecast.
        if result is None or "directional_accuracy" not in result:
            continue

        predicted_price = result["predicted_price"]
        accuracy = result["directional_accuracy"]

        # Use performance above 50% as voting weight
        weight = max(0.0, accuracy - 50.0)

        if predicted_price > latest_close:
            buy_weight += weight
        elif predicted_price < latest_close:
            sell_weight += weight

    total_weight = buy_weight + sell_weight

    if total_weight == 0:
        return {
            "signal": "UNRELIABLE",
            "score": 0.0,
            "message": "No model demonstrated directional accuracy above 50%."
        }

    if buy_weight > sell_weight:
        signal = "BUY"
    elif sell_weight > buy_weight:
        signal = "SELL"
    else: 
        signal = "HOLD"


    score = max(buy_weight, sell_weight) / total_weight * 100

    return {
        "signal": signal,
        "score": round(score, 2),
        "message": "Experimental model agreement score"
    }
