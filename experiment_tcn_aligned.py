"""
Temporal CNN on the aligned TSLA comparison.

The supplementary comparison evaluates Linear Regression, Random Forest,
LSTM and the persistence baseline on the same saved TSLA data:

    raw prices   submission_datasets/supplementary/TSLA_raw_prices.csv
    training     2024-12-04 to 2026-04-22  (345 target days)
    validation   2026-04-23 to 2026-07-06  (50 target days)
    testing      2026-07-07 to 2026-11-25  (101 target days)

This script adds the Temporal CNN (temporal_cnn_model.py) to that
comparison using the same saved prices and the same target days, so its
numbers can be compared directly with the other models.

Differences from the other models, by design of the TCN:
* Input: the last 30 daily returns instead of the last 5 prices.
  The first 26 training days do not have 30 earlier returns, so the TCN
  trains on 319 of the 345 training days. Validation and testing days
  are identical to the other models.
* Target: the next daily return, converted back into a price with
  predicted_price = previous_close * (1 + predicted_return).
* Scaling uses the mean and standard deviation of training returns only.

Neural network results change with the random seed, so the model is
trained with five seeds. The main row uses seed 42 (the project default);
all five runs are saved so the spread can be reported.

Run:
    .venv\\Scripts\\python.exe experiment_tcn_aligned.py

Outputs (written to both supplementary_comparison/ and
submission_datasets/supplementary/):
    aligned_results.csv              Temporal CNN row added
    aligned_predictions.csv          Temporal CNN column added
    temporal_cnn_learning_history.csv
    temporal_cnn_seed_runs.csv
"""

import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

import temporal_cnn_model as tcn


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "submission_datasets" / "supplementary"
OUTPUT_DIRS = [ROOT / "supplementary_comparison", DATA_DIR]

MODEL_NAME = "Temporal CNN"
BASELINE_NAME = "Persistence Baseline"
SEEDS = [42, 1, 7, 123, 2026]


def load_split_indices(prices):
    """Raw-price row numbers of the target days in each saved split."""
    indices = {}

    for split in ["training", "validation", "testing"]:
        dates = pd.read_csv(DATA_DIR / f"TSLA_{split}.csv")["Date"]
        rows = prices.index[prices["Date"].isin(dates)].to_numpy()

        if len(rows) != len(dates):
            raise ValueError(f"{split} dates are missing from raw prices")

        indices[split] = rows

    return indices


def build_samples(close, returns, target_rows, mean, std):
    """
    Input for target day k: the 30 returns before day k (days k-30..k-1).
    Target: the return on day k. Only uses prices before day k as input.
    """
    lookback = tcn.LOOKBACK
    rows = np.array([k for k in target_rows if k - lookback >= 1])

    X = np.stack([
        (returns[k - lookback:k] - mean) / std
        for k in rows
    ])[..., np.newaxis].astype("float32")

    y = ((returns[rows] - mean) / std).astype("float32")

    return rows, X, y


def score(predicted, actual, previous):
    mae = float(np.mean(np.abs(predicted - actual)))
    direction = np.sign(predicted - previous) == np.sign(actual - previous)
    return mae, float(direction.mean() * 100)


def run(seed, close, returns, indices):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    # Scaling statistics come from training-period returns only.
    train_returns = returns[1:indices["training"].max() + 1]
    mean, std = train_returns.mean(), train_returns.std()

    samples = {
        split: build_samples(close, returns, rows, mean, std)
        for split, rows in indices.items()
    }

    model = tcn.build_temporal_cnn(tcn.LOOKBACK)

    history = model.fit(
        samples["training"][1],
        samples["training"][2],
        validation_data=(samples["validation"][1], samples["validation"][2]),
        epochs=tcn.MAX_EPOCHS,
        batch_size=tcn.BATCH_SIZE,
        shuffle=False,
        callbacks=[EarlyStopping(
            monitor="val_loss",
            patience=tcn.PATIENCE,
            restore_best_weights=True
        )],
        verbose=0
    )

    results = {"seed": seed, "epochs": len(history.history["loss"])}
    predictions = {}

    for split, (rows, X, _) in samples.items():
        predicted_return = model.predict(X, verbose=0).ravel() * std + mean
        previous = close[rows - 1]
        predicted = previous * (1 + predicted_return)

        mae, accuracy = score(predicted, close[rows], previous)
        results[f"{split}_mae"] = mae
        results[f"{split}_directional_accuracy"] = accuracy
        results[f"{split}_days"] = len(rows)
        predictions[split] = pd.Series(predicted, index=rows)

    return results, predictions, history.history


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        csv.writer(file, lineterminator="\n").writerows(rows)


def main():
    prices = pd.read_csv(DATA_DIR / "TSLA_raw_prices.csv")
    close = prices["Close"].to_numpy(dtype="float64")

    returns = np.full(len(close), np.nan)
    returns[1:] = close[1:] / close[:-1] - 1

    indices = load_split_indices(prices)

    runs, main_predictions, main_history = [], None, None

    for seed in SEEDS:
        results, predictions, history = run(seed, close, returns, indices)
        runs.append(results)
        print(
            f"seed {seed:>4}: test MAE ${results['testing_mae']:.2f}, "
            f"direction {results['testing_directional_accuracy']:.2f}%, "
            f"{results['epochs']} epochs"
        )

        if seed == SEEDS[0]:
            main = results
            main_predictions, main_history = predictions, history

    seed_runs = pd.DataFrame(runs)
    test_mae = seed_runs["testing_mae"]
    print(
        f"\nAcross {len(SEEDS)} seeds: test MAE "
        f"${test_mae.mean():.2f} +/- {test_mae.std():.2f} "
        f"(min ${test_mae.min():.2f}, max ${test_mae.max():.2f})"
    )

    test_dates = list(prices["Date"].iloc[indices["testing"]])
    main_row = [
        MODEL_NAME,
        repr(main["training_mae"]),
        repr(main["validation_mae"]),
        repr(main["testing_mae"]),
        repr(main["testing_directional_accuracy"]),
    ]
    test_predictions = [repr(float(v)) for v in main_predictions["testing"]]

    # Edit the saved CSVs as text so the other models' values stay
    # byte-for-byte as they were; only the Temporal CNN is added.
    for output_dir in OUTPUT_DIRS:
        results_path = output_dir / "aligned_results.csv"
        rows = [r for r in read_rows(results_path) if r[0] != MODEL_NAME]
        baseline = [i for i, r in enumerate(rows) if r[0] == BASELINE_NAME][0]
        rows.insert(baseline, main_row)
        write_rows(results_path, rows)

        predictions_path = output_dir / "aligned_predictions.csv"
        rows = read_rows(predictions_path)

        if [r[0] for r in rows[1:]] != test_dates:
            raise ValueError("Test dates do not match aligned_predictions.csv")

        if MODEL_NAME in rows[0]:
            old = rows[0].index(MODEL_NAME)
            rows = [r[:old] + r[old + 1:] for r in rows]

        column = rows[0].index(BASELINE_NAME)
        values = [MODEL_NAME] + test_predictions
        rows = [r[:column] + [v] + r[column:] for r, v in zip(rows, values)]
        write_rows(predictions_path, rows)

        pd.DataFrame(main_history).rename_axis("Epoch_Index").to_csv(
            output_dir / "temporal_cnn_learning_history.csv"
        )
        seed_runs.to_csv(output_dir / "temporal_cnn_seed_runs.csv", index=False)

    print("\n" + pd.read_csv(OUTPUT_DIRS[0] / "aligned_results.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
