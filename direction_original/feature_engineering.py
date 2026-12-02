# =============================================================================
# File: feature_engineering.py
# Purpose: Transform historical stock data into machine learning features.
#
# Design Decisions:
# - Shared by all machine learning models.
# - Uses relative prices and returns instead of absolute price levels.
# - Captures momentum, volatility, trends, and trading volume.
# - Uses only current and past observations to prevent data leakage.
# - Preserves the original dataset.
# - Leaves missing-value handling to the dataset preparation stage.
# =============================================================================

FEATURE_COLUMNS = [
    "Return_1D",
    "Return_5D",
    "Return_20D",
    "SMA_Ratio_5",
    "SMA_Ratio_20",
    "Volatility_20D",
    "Volume_Ratio",
    "Daily_Range",
    "Open_Close_Return"
]


def create_features(data):
    data = data.copy()

    close = data["Close"]
    volume = data["Volume"]

    # Price momentum
    data["Return_1D"] = close.pct_change(1)
    data["Return_5D"] = close.pct_change(5)
    data["Return_20D"] = close.pct_change(20)

    # Moving average ratios
    data["SMA_Ratio_5"] = close / close.rolling(5).mean() - 1
    data["SMA_Ratio_20"] = close / close.rolling(20).mean() - 1

    # Historical volatility
    data["Volatility_20D"] = data["Return_1D"].rolling(20).std()

    # Relative trading volume
    data["Volume_Ratio"] = volume / volume.rolling(20).mean()

    # Intraday price behavior
    data["Daily_Range"] = (
        data["High"] - data["Low"]
    ) / data["Open"]

    data["Open_Close_Return"] = (
        data["Close"] / data["Open"]
    ) - 1

    return data
