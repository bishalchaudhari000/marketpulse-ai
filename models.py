from market_data_utils import remove_incomplete_current_day
from lstm_model import predict_lstm
from temporal_cnn_model import predict_temporal_cnn
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np
from signals import calculate_signal


def predict_stock(ticker):
    ticker = ticker.upper()

    # Download historical market data
    data = yf.download(
        ticker,
        period="2y",
        auto_adjust=True,
        progress=False
    )
    data = remove_incomplete_current_day(data)
    
    if data.empty:
        return {"error": "No stock data found"}

    close = data["Close"].squeeze().sort_index()

    # Remove unavailable trailing closing prices.
    close = close.replace([np.inf, -np.inf], np.nan)

    last_valid = close.last_valid_index()

    if last_valid is None:
        raise ValueError("No valid closing prices available.")

    if last_valid != close.index[-1]:
        print(
            f"WARNING: {ticker} has missing recent prices. "
            f"Using data through {last_valid.date()}."
        )

    close = close.loc[:last_valid]

    if close.isna().any():
        raise ValueError("Historical closing prices contain gaps.")

    if len(close) < 100:
        raise ValueError("Insufficient valid historical prices.")

    print(f"{ticker} forecast origin: {close.index[-1].date()}")

    # Build features using the previous 5 closing prices
    features = pd.DataFrame({
        f"lag_{lag}": close.shift(lag)
        for lag in range(1, 6)
    })

    features["target"] = close
    features = features.dropna()

    X = features.drop(columns=["target"])
    y = features["target"]

    # Chronological train/test split
    split = int(len(X) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # Both models use identical training and testing data
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=42
        )
    }

    # Latest 5 closing prices for the next prediction
    latest = pd.DataFrame([{
        f"lag_{lag}": float(close.iloc[-lag])
        for lag in range(1, 6)
    }])

    results = {}
    baseline_predictions = X_test["lag_1"]
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)

    results["Baseline"] = {
    "predicted_price": round(float(close.iloc[-1]), 2),
    "test_mae": round(float(baseline_mae), 2)
}
    
    
    
    
    chart_data = pd.DataFrame({
    "Date": y_test.index.strftime("%Y-%m-%d"),
    "Actual": y_test.to_numpy()
})
    chart_data["Baseline"] = baseline_predictions.to_numpy()

    for name, model in models.items():
        model.fit(X_train, y_train)

        test_predictions = model.predict(X_test)
        chart_data[name] = test_predictions
        mae = mean_absolute_error(y_test, test_predictions)
        
        previous_close = X_test["lag_1"].to_numpy()

        actual_direction = np.sign(
            y_test.to_numpy() - previous_close
        )

        predicted_direction = np.sign(
            test_predictions - previous_close
        )

        directional_accuracy = np.mean(
            actual_direction == predicted_direction
        ) * 100


        next_price = model.predict(latest)[0]
        
        
        results[name] = {
            "predicted_price": round(float(next_price), 2),
            "test_mae": round(float(mae), 2),
            "directional_accuracy": round(float(directional_accuracy), 2)
        }

        
    # Run the LSTM model
    lstm_results = predict_lstm(ticker)

    results["LSTM"] = {
    "predicted_price": lstm_results["predicted_price"],
    "test_mae": lstm_results["test_mae"],
    "directional_accuracy": lstm_results["directional_accuracy"]
}
    # Optimized Random Forest - COMPE 510 Experiments 2-5
    from optimized_rf import predict_optimized_rf

    optimized_result, optimized_predictions = predict_optimized_rf(
        close,
        X_train.index,
        X_test.index
    )

    results["Random Forest - Optimized"] = optimized_result
    chart_data["Random Forest - Optimized"] = optimized_predictions

    # Temporal CNN - third beyond-the-course model.
    # If it fails (for example, a stock with too little history), the
    # other forecasts are still returned.
    try:
        tcn = predict_temporal_cnn(ticker)

        results["Temporal CNN"] = {
            "predicted_price": tcn["predicted_price"],
            "test_mae": tcn["test_mae"],
            "directional_accuracy": tcn["directional_accuracy"],
            "baseline_test_mae": tcn["baseline_test_mae"]
        }

        # Its test period covers these chart dates, so it can be drawn
        # on the same Actual vs. Predicted chart.
        tcn_predictions = {
            row["date"]: row["predicted"]
            for row in tcn["test_predictions"]
        }
        chart_data["Temporal CNN"] = chart_data["Date"].map(tcn_predictions)

    except Exception as error:
        print(f"WARNING: Temporal CNN unavailable for {ticker}: {error}")

    signal_result = calculate_signal(
    results,
    float(close.iloc[-1])
)
    return {
    "ticker": ticker,
    "latest_close": round(float(close.iloc[-1]), 2),
    "latest_date": str(close.index[-1].date()),
    "models": results,
    "trading_signal": signal_result,
    # Missing values (a model with no prediction on a date) become null,
    # because NaN is not valid JSON.
    "chart_data": (
        chart_data.round(2).astype(object)
        .where(chart_data.notna(), None)
        .to_dict(orient="records")
    )
    
}
