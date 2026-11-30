"""COMPE 510: fixed-model, multi-horizon retrospective experiment.
Run from the MarketPulse project directory. Does not modify application code.
"""
import os
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

TICKERS = ['AAPL', 'MSFT', 'NVDA', 'TSLA', 'AMZN', 'GOOGL']
HORIZONS = [1, 5, 10, 20]
START, END = '2016-11-26', '2026-11-26'  # end is exclusive
TEST_START = '2024-01-01'
GAP = max(HORIZONS)
N_SPLITS = 4
FEATURES = ['Return_1D', 'Return_5D', 'Return_20D', 'SMA_Ratio_5',
            'SMA_Ratio_20', 'Volatility_20D', 'Volume_Ratio',
            'Daily_Range', 'Open_Close_Return']
MODELS = ['Majority baseline', 'Logistic Regression', 'Random Forest', 'SVM']

def prepare(data):
    data = data.copy().sort_index()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.loc[~data.index.duplicated(keep='first')]
    if isinstance(data.index, pd.DatetimeIndex) and data.index.tz is not None:
        data.index = data.index.tz_localize(None)
    close, volume = data['Close'], data['Volume']
    f = pd.DataFrame(index=data.index)
    for h in (1, 5, 20):
        f[f'Return_{h}D'] = close.pct_change(h, fill_method=None)
    for h in (5, 20):
        f[f'SMA_Ratio_{h}'] = close / close.rolling(h).mean() - 1
    f['Volatility_20D'] = f['Return_1D'].rolling(20).std()
    f['Volume_Ratio'] = volume / volume.rolling(20).mean()
    f['Daily_Range'] = (data['High'] - data['Low']) / data['Open']
    f['Open_Close_Return'] = close / data['Open'] - 1
    # Features at date t are known at its close. Labels use t+h.
    # Drop unknown future returns BEFORE converting them into binary labels.
    for h in HORIZONS:
        f[f'future_{h}'] = close.shift(-h) / close - 1
        f[f'target_date_{h}'] = pd.Series(data.index, index=data.index).shift(-h)
    f = f.replace([np.inf, -np.inf], np.nan).dropna()
    for h in HORIZONS:
        f[f'y_{h}'] = (f[f'future_{h}'] > 0).astype(int)
    return f

def model_for(name):
    if name == 'Logistic Regression':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    if name == 'Random Forest':
        return RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=1, random_state=42, n_jobs=1)
    if name == 'SVM':
        return make_pipeline(StandardScaler(), SVC(kernel='rbf', C=1.0, gamma='scale'))
    raise ValueError(name)

def predict(name, train, evaluate, h):
    y = train[f'y_{h}']
    # Fit baseline using training labels only. Ties choose 0 deterministically.
    majority = int(y.mean() > 0.5)
    if name == 'Majority baseline' or y.nunique() < 2:
        return np.full(len(evaluate), majority, dtype=int)
    model = model_for(name)
    model.fit(train[FEATURES], y)
    return model.predict(evaluate[FEATURES])

def metrics(actual, predicted):
    actual = np.asarray(actual)
    return {'Accuracy': 100 * accuracy_score(actual, predicted),
            'Balanced_Accuracy': 100 * balanced_accuracy_score(actual, predicted) if np.unique(actual).size == 2 else np.nan,
            'F1': 100 * f1_score(actual, predicted, pos_label=1, zero_division=0)}

def run_stock(ticker, data):
    f = prepare(data)
    test = f.loc[f.index >= TEST_START]
    # Purge all training labels that reach the first test origin, even at 20 days.
    if test.empty:
        raise ValueError('No eligible test observations.')
    train = f.loc[(f.index < test.index[0]) & (f[f'target_date_{GAP}'] < test.index[0])]
    if len(train) < 150 or len(test) < 40:
        raise ValueError('Not enough chronological observations.')
    folds = list(TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP).split(train))
    # Confirm exact future dates do not cross boundaries (not just row indices).
    assert train[f'target_date_{GAP}'].max() < test.index[0]
    for a, b in folds:
        assert train.iloc[a][f'target_date_{GAP}'].max() < train.iloc[b].index[0]
    print(f'  Train: {len(train)} | Test: {len(test)} | Origins: {test.index[0].date()} to {test.index[-1].date()}', flush=True)
    rows, prediction_frames = [], []
    for h in HORIZONS:
        label = f'y_{h}'
        actual = test[label].to_numpy()
        # A fixed, date-aware non-overlapping subsample of test windows.
        keep, last_end = [], None
        for j, (origin, target_date) in enumerate(zip(test.index, test[f'target_date_{h}'])):
            if last_end is None or origin >= last_end:
                keep.append(j)
                last_end = target_date
        for name in MODELS:
            cv_scores = []
            for a, b in folds:
                tr, val = train.iloc[a], train.iloc[b]
                cv_scores.append(metrics(val[label], predict(name, tr, val, h)))
            cv_mean = pd.DataFrame(cv_scores).mean()
            predictions = predict(name, train, test, h)
            scores = metrics(actual, predictions)
            nonoverlap = metrics(actual[keep], predictions[keep])
            row = {'Stock': ticker, 'Horizon': h, 'Model': name,
                   'Training_N': len(train), 'Test_N': len(test),
                   'Test_Start': str(test.index[0].date()), 'Test_End': str(test.index[-1].date()),
                   'Train_Up_pct': 100 * train[label].mean(), 'Test_Up_pct': 100 * actual.mean(),
                   **{f'CV_{k}': v for k, v in cv_mean.items()},
                   **{f'Test_{k}': v for k, v in scores.items()},
                   'Nonoverlap_N': len(keep),
                   **{f'Nonoverlap_{k}': v for k, v in nonoverlap.items()}}
            rows.append(row)
            prediction_frames.append(pd.DataFrame({'Stock': ticker, 'Horizon': h, 'Model': name,
                'Origin_Date': test.index, 'Target_Date': test[f'target_date_{h}'].to_numpy(),
                'Actual': actual, 'Prediction': predictions, 'Nonoverlap': np.isin(np.arange(len(test)), keep)}))
            print(f'  {h:2d}D | {name:18s} | CV balanced {cv_mean["Balanced_Accuracy"]:6.2f}% | '
                  f'Test accuracy {scores["Accuracy"]:6.2f}% | Balanced {scores["Balanced_Accuracy"]:6.2f}%', flush=True)
    return rows, prediction_frames

def main():
    import yfinance as yf
    output = Path('experiment_7_results')
    output.mkdir(exist_ok=True)
    rows, predictions, failures = [], [], []
    print('\n=== EXPERIMENT 7: PREDICTION HORIZONS ===', flush=True)
    print('Fixed models; no hyperparameter tuning. One CPU worker. Retrospective evaluation.', flush=True)
    for ticker in TICKERS:
        print(f'\nAnalyzing {ticker}...', flush=True)
        try:
            data = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False, threads=False)
            if data.empty:
                raise ValueError('No data returned by Yahoo Finance.')
            data.to_csv(output / f'{ticker}_history.csv')
            stock_rows, stock_predictions = run_stock(ticker, data)
            rows.extend(stock_rows)
            predictions.extend(stock_predictions)
        except Exception as exc:
            failures.append({'Stock': ticker, 'Error': str(exc)})
            print(f'  ERROR: {ticker}: {exc}', flush=True)
        if rows:
            pd.DataFrame(rows).to_csv(output / 'model_results.csv', index=False)
            pd.concat(predictions, ignore_index=True).to_csv(output / 'test_predictions.csv', index=False)
    pd.DataFrame(failures, columns=['Stock', 'Error']).to_csv(output / 'errors.csv', index=False)
    if not rows:
        print('No completed stocks; inspect errors.csv.'); return
    detail = pd.DataFrame(rows)
    baseline = detail.loc[detail.Model == 'Majority baseline', ['Stock', 'Horizon', 'Test_Accuracy', 'Nonoverlap_Accuracy']].rename(columns={'Test_Accuracy': 'Baseline_Accuracy', 'Nonoverlap_Accuracy': 'Baseline_Nonoverlap_Accuracy'})
    detail = detail.merge(baseline, on=['Stock', 'Horizon'], validate='many_to_one')
    detail['Accuracy_Gain_pp'] = detail.Test_Accuracy - detail.Baseline_Accuracy
    detail['Nonoverlap_Gain_pp'] = detail.Nonoverlap_Accuracy - detail.Baseline_Nonoverlap_Accuracy
    detail.to_csv(output / 'model_results.csv', index=False)
    cols = ['CV_Accuracy', 'CV_Balanced_Accuracy', 'Test_Accuracy', 'Test_Balanced_Accuracy', 'Test_F1', 'Accuracy_Gain_pp', 'Nonoverlap_Accuracy', 'Nonoverlap_Gain_pp']
    summary = detail.groupby(['Horizon', 'Model'], sort=False)[cols].mean().reset_index()
    summary['Stocks'] = detail.groupby(['Horizon', 'Model'], sort=False).size().to_numpy()
    summary = summary.sort_values(['Horizon', 'Model'])
    summary.to_csv(output / 'horizon_summary.csv', index=False)
    print('\n=== FINAL HORIZON COMPARISON (MEAN ACROSS STOCKS, %) ===')
    print(summary[['Horizon', 'Model', 'Stocks', 'CV_Balanced_Accuracy', 'Test_Accuracy', 'Test_Balanced_Accuracy', 'Accuracy_Gain_pp', 'Nonoverlap_Accuracy', 'Nonoverlap_Gain_pp']].round(2).to_string(index=False))
    print(f'\nStocks completed: {detail.Stock.nunique()}/{len(TICKERS)}')
    print(f'ML configurations completed: {(detail.Model != "Majority baseline").sum()}/72')
    print(f'Results saved in: {output.resolve()}')
    print('=== EXPERIMENT COMPLETE ===')

if __name__ == '__main__':
    main()
