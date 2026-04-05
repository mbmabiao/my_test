import warnings
warnings.filterwarnings("ignore")

import os
import json
from typing import List, Tuple, Dict
from collections import OrderedDict

import numpy as np
import pandas as pd
import yfinance as yf
import joblib

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# =========================================================
# CONFIG
# =========================================================

# ---------------------------------------------------------
# Universe
# ---------------------------------------------------------
INDEX_SYMBOLS = [
    "^GSPC",   # S&P 500
    "^IXIC",   # Nasdaq Composite
    "^DJI",    # Dow Jones Industrial Average
    "^RUT",    # Russell 2000
    "^NYA",    # NYSE Composite
]

BENCHMARK_SYMBOL = "^GSPC"
FINAL_TEST_SYMBOL = "^GSPC"

# ---------------------------------------------------------
# Date range
# ---------------------------------------------------------
DATA_START = "2010-01-01"
DATA_END   = "2025-12-31"

TRAIN_END   = "2020-12-31"
VALID_START = "2021-01-01"
VALID_END   = "2023-12-31"
TEST_START  = "2024-01-01"
TEST_END    = "2025-12-31"

# ---------------------------------------------------------
# Output
# ---------------------------------------------------------
OUTPUT_DIR = "./breakout_compact_round_results"

# ---------------------------------------------------------
# Breakout label settings
# ---------------------------------------------------------
BREAKOUT_WINDOW = 20
LOOKAHEAD_DAYS = 5
HOLD_DAYS_FOR_FAILURE_CHECK = 3

UPSIDE_ATR_MULTIPLE = 1.2
DOWNSIDE_ATR_MULTIPLE = 0.6

# ---------------------------------------------------------
# Model settings
# ---------------------------------------------------------
RANDOM_STATE = 42
PREDICTION_THRESHOLD = 0.50
BEST_THRESHOLD_GRID = np.arange(0.30, 0.81, 0.05)

XGB_PARAMS = {
    "n_estimators": 150,
    "max_depth": 2,
    "learning_rate": 0.03,
    "subsample": 0.7,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "min_child_weight": 15,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": 4,
    "tree_method": "hist",
}

# =========================================================
# COMPACT FEATURE GROUPS
# =========================================================

BREAKOUT_CORE = [
    "breakout_pct_high_10",
    "breakout_pct_high_20",
    "is_close_breakout_20",
    "dist_to_high_20",
]

VOLUME_CONFIRM_COMPACT = [
    "vol_ratio_20",
    "vol_zscore_20",
]

TREND_CONTEXT_COMPACT = [
    "close_to_ma20",
    "close_to_ma60",
    "ma10_to_ma20",
    "slope_ma20",
]

VOLATILITY_COMPRESSION_COMPACT = [
    "atr_ratio",
    "std_ret_10",
    "bb_width",
]

RELATIVE_STRENGTH_COMPACT = [
    "rs_20_vs_benchmark",
    "relative_price_to_benchmark",
]

# =========================================================
# MANUAL EXPERIMENTS
# =========================================================

EXPERIMENTS = OrderedDict({
    "compact_baseline_breakout": BREAKOUT_CORE,
    "compact_breakout_plus_trend": (
        BREAKOUT_CORE + TREND_CONTEXT_COMPACT
    ),
    "compact_breakout_plus_volume_plus_trend": (
        BREAKOUT_CORE + VOLUME_CONFIRM_COMPACT + TREND_CONTEXT_COMPACT
    ),
    "compact_breakout_plus_volatility_plus_relative_strength": (
        BREAKOUT_CORE + VOLATILITY_COMPRESSION_COMPACT + RELATIVE_STRENGTH_COMPACT
    ),
})

# =========================================================
# HELPERS
# =========================================================

def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_div(a, b, fill_value=0.0):
    out = np.where(np.abs(b) > 1e-12, a / b, np.nan)
    if np.isscalar(out):
        return fill_value if pd.isna(out) else out
    return np.nan_to_num(out, nan=fill_value, posinf=fill_value, neginf=fill_value)


def deduplicate_features(features: List[str]) -> List[str]:
    seen = set()
    out = []
    for f in features:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def download_symbol(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)

    if df is None or df.empty:
        raise ValueError(f"No data downloaded for {symbol}")

    df = df.copy()
    df.index = pd.to_datetime(df.index)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"{symbol} missing required column: {c}")

    df = df[required].sort_index()
    df["symbol"] = symbol
    return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - prev_close).abs()
    tr3 = (df["Low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def add_basic_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # returns
    d["ret_1"] = d["Close"].pct_change()
    d["ret_5"] = d["Close"].pct_change(5)
    d["ret_10"] = d["Close"].pct_change(10)
    d["ret_20"] = d["Close"].pct_change(20)

    # moving averages
    for w in [5, 10, 20, 60]:
        d[f"ma{w}"] = d["Close"].rolling(w, min_periods=w).mean()

    # rolling highs/lows using prior bars only
    for w in [10, 20, 60]:
        d[f"rolling_high_{w}"] = d["High"].shift(1).rolling(w, min_periods=w).max()
        d[f"rolling_low_{w}"] = d["Low"].shift(1).rolling(w, min_periods=w).min()

    # ATR
    d["atr14"] = compute_atr(d, period=14)

    # volatility / compression
    d["std_ret_5"] = d["ret_1"].rolling(5, min_periods=5).std()
    d["std_ret_10"] = d["ret_1"].rolling(10, min_periods=10).std()

    d["range_5"] = safe_div(
        d["High"].rolling(5, min_periods=5).max() - d["Low"].rolling(5, min_periods=5).min(),
        d["Close"]
    )
    d["range_10"] = safe_div(
        d["High"].rolling(10, min_periods=10).max() - d["Low"].rolling(10, min_periods=10).min(),
        d["Close"]
    )

    bb_mid = d["Close"].rolling(20, min_periods=20).mean()
    bb_std = d["Close"].rolling(20, min_periods=20).std()
    bb_up = bb_mid + 2 * bb_std
    bb_dn = bb_mid - 2 * bb_std
    d["bb_width"] = safe_div((bb_up - bb_dn), bb_mid)

    # volume stats
    d["vol_ma_5"] = d["Volume"].rolling(5, min_periods=5).mean()
    d["vol_ma_20"] = d["Volume"].rolling(20, min_periods=20).mean()
    d["vol_std_20"] = d["Volume"].rolling(20, min_periods=20).std()

    return d


def add_breakout_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # breakout magnitude
    d["breakout_pct_high_10"] = safe_div(d["Close"], d["rolling_high_10"]) - 1.0
    d["breakout_pct_high_20"] = safe_div(d["Close"], d["rolling_high_20"]) - 1.0
    d["breakout_pct_high_60"] = safe_div(d["Close"], d["rolling_high_60"]) - 1.0

    # breakout flags
    d["is_close_breakout_10"] = (d["Close"] > d["rolling_high_10"]).astype(int)
    d["is_close_breakout_20"] = (d["Close"] > d["rolling_high_20"]).astype(int)
    d["is_close_breakout_60"] = (d["Close"] > d["rolling_high_60"]).astype(int)

    # distance to highs
    d["dist_to_high_20"] = safe_div(d["Close"], d["rolling_high_20"]) - 1.0
    d["dist_to_high_60"] = safe_div(d["Close"], d["rolling_high_60"]) - 1.0

    # volume confirmation
    d["vol_ratio_5"] = safe_div(d["Volume"], d["vol_ma_5"])
    d["vol_ratio_20"] = safe_div(d["Volume"], d["vol_ma_20"])
    d["vol_zscore_20"] = safe_div(d["Volume"] - d["vol_ma_20"], d["vol_std_20"])
    d["is_volume_confirmed_breakout"] = (
        (d["is_close_breakout_20"] == 1) & (d["vol_ratio_20"] > 1.2)
    ).astype(int)

    # trend context
    d["close_to_ma5"] = safe_div(d["Close"], d["ma5"]) - 1.0
    d["close_to_ma10"] = safe_div(d["Close"], d["ma10"]) - 1.0
    d["close_to_ma20"] = safe_div(d["Close"], d["ma20"]) - 1.0
    d["close_to_ma60"] = safe_div(d["Close"], d["ma60"]) - 1.0

    d["ma5_to_ma20"] = safe_div(d["ma5"], d["ma20"]) - 1.0
    d["ma10_to_ma20"] = safe_div(d["ma10"], d["ma20"]) - 1.0
    d["ma20_to_ma60"] = safe_div(d["ma20"], d["ma60"]) - 1.0

    d["slope_ma10"] = safe_div(d["ma10"], d["ma10"].shift(5)) - 1.0
    d["slope_ma20"] = safe_div(d["ma20"], d["ma20"].shift(5)) - 1.0
    d["slope_ma60"] = safe_div(d["ma60"], d["ma60"].shift(5)) - 1.0

    # volatility
    d["atr_ratio"] = safe_div(d["atr14"], d["Close"])

    # candle quality
    candle_range = (d["High"] - d["Low"]).replace(0, np.nan)
    body = (d["Close"] - d["Open"]).abs()
    upper_wick = d["High"] - d[["Open", "Close"]].max(axis=1)
    lower_wick = d[["Open", "Close"]].min(axis=1) - d["Low"]

    d["body_pct"] = safe_div(body, candle_range)
    d["upper_wick_pct"] = safe_div(upper_wick, candle_range)
    d["lower_wick_pct"] = safe_div(lower_wick, candle_range)
    d["close_pos"] = safe_div(d["Close"] - d["Low"], candle_range)
    d["is_bullish"] = (d["Close"] > d["Open"]).astype(int)
    d["is_bullish_breakout"] = (
        (d["is_bullish"] == 1) & (d["is_close_breakout_20"] == 1)
    ).astype(int)

    return d


def add_relative_strength_and_benchmark_features(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame
) -> pd.DataFrame:
    d = df.copy()
    bm = benchmark_df.copy()

    bm_cols = [
        "Close", "ret_5", "ret_20", "ma20", "ma60", "atr14"
    ]
    bm = bm[bm_cols].rename(columns={
        "Close": "bm_close",
        "ret_5": "bm_ret_5",
        "ret_20": "bm_ret_20",
        "ma20": "bm_ma20",
        "ma60": "bm_ma60",
        "atr14": "bm_atr14",
    })

    d = d.join(bm, how="left")

    # relative strength
    d["rs_5_vs_benchmark"] = d["ret_5"] - d["bm_ret_5"]
    d["rs_20_vs_benchmark"] = d["ret_20"] - d["bm_ret_20"]
    d["relative_price_to_benchmark"] = safe_div(d["Close"], d["bm_close"])

    # benchmark regime
    d["bm_close_to_ma20"] = safe_div(d["bm_close"], d["bm_ma20"]) - 1.0
    d["bm_close_to_ma60"] = safe_div(d["bm_close"], d["bm_ma60"]) - 1.0
    d["bm_return_5"] = d["bm_ret_5"]
    d["bm_return_20"] = d["bm_ret_20"]
    d["bm_atr_ratio"] = safe_div(d["bm_atr14"], d["bm_close"])

    return d


def generate_valid_breakout_label(
    df: pd.DataFrame,
    breakout_window: int = BREAKOUT_WINDOW,
    lookahead_days: int = LOOKAHEAD_DAYS,
    hold_days_for_failure_check: int = HOLD_DAYS_FOR_FAILURE_CHECK,
    upside_atr_multiple: float = UPSIDE_ATR_MULTIPLE,
    downside_atr_multiple: float = DOWNSIDE_ATR_MULTIPLE
) -> pd.DataFrame:
    d = df.copy()

    breakout_level = d[f"rolling_high_{breakout_window}"]

    future_max_high = pd.concat(
        [d["High"].shift(-i) for i in range(1, lookahead_days + 1)],
        axis=1
    ).max(axis=1)

    future_min_low_hold = pd.concat(
        [d["Low"].shift(-i) for i in range(1, hold_days_for_failure_check + 1)],
        axis=1
    ).min(axis=1)

    future_upside = future_max_high - d["Close"]
    failure_below_breakout = breakout_level - future_min_low_hold

    d["candidate_breakout"] = (d["Close"] > breakout_level).astype(int)

    d["label"] = (
        (d["candidate_breakout"] == 1) &
        (future_upside > upside_atr_multiple * d["atr14"]) &
        (failure_below_breakout < downside_atr_multiple * d["atr14"])
    ).astype(int)

    d["future_max_high"] = future_max_high
    d["future_min_low_hold"] = future_min_low_hold
    d["future_upside_abs"] = future_upside
    d["failure_below_breakout_abs"] = failure_below_breakout

    d["future_upside_pct_from_close"] = safe_div(future_max_high, d["Close"]) - 1.0
    d["future_hold_drawdown_pct_from_breakout"] = safe_div(future_min_low_hold, breakout_level) - 1.0

    d["date"] = d.index
    return d


def build_features_for_symbol(
    raw_df: pd.DataFrame,
    benchmark_features_df: pd.DataFrame
) -> pd.DataFrame:
    d = raw_df.copy()
    d = add_basic_indicators(d)
    d = add_breakout_features(d)
    d = add_relative_strength_and_benchmark_features(d, benchmark_features_df)
    d = generate_valid_breakout_label(d)
    return d


def split_dataset_by_date(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = df[df["date"] <= pd.Timestamp(TRAIN_END)].copy()
    valid_df = df[(df["date"] >= pd.Timestamp(VALID_START)) & (df["date"] <= pd.Timestamp(VALID_END))].copy()
    test_df  = df[(df["date"] >= pd.Timestamp(TEST_START)) & (df["date"] <= pd.Timestamp(TEST_END))].copy()
    return train_df, valid_df, test_df


def prepare_xy(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.Series]:
    x = df[feature_cols].copy()
    y = df["label"].astype(int).copy()
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x, y


def compute_class_weight_scale_pos_weight(y: pd.Series) -> float:
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0:
        return 1.0
    return max(1.0, neg / pos)


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {}
    metrics["threshold"] = float(threshold)
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
    metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)

    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    else:
        metrics["roc_auc"] = np.nan
        metrics["pr_auc"] = np.nan

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics["tn"] = int(tn)
    metrics["fp"] = int(fp)
    metrics["fn"] = int(fn)
    metrics["tp"] = int(tp)

    return metrics


def scan_thresholds(y_true: pd.Series, y_prob: np.ndarray) -> pd.DataFrame:
    rows = []
    for th in BEST_THRESHOLD_GRID:
        rows.append(evaluate_predictions(y_true, y_prob, float(round(th, 2))))
    return pd.DataFrame(rows)


def summarise_dataset(name: str, df: pd.DataFrame) -> None:
    total = len(df)
    pos = int(df["label"].sum()) if "label" in df.columns else 0
    neg = total - pos
    rate = pos / total if total > 0 else 0.0
    print(f"{name}: rows={total}, pos={pos}, neg={neg}, pos_rate={rate:.4f}")


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# =========================================================
# EXPERIMENT RUNNER
# =========================================================

def run_single_experiment(
    exp_name: str,
    feature_cols: List[str],
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_root: str
) -> Dict[str, float]:
    feature_cols = deduplicate_features(feature_cols)

    exp_dir = os.path.join(output_root, exp_name)
    ensure_output_dir(exp_dir)

    x_train, y_train = prepare_xy(train_df, feature_cols)
    x_valid, y_valid = prepare_xy(valid_df, feature_cols)
    x_test, y_test = prepare_xy(test_df, feature_cols)

    scale_pos_weight = compute_class_weight_scale_pos_weight(y_train)

    params = dict(XGB_PARAMS)
    params["scale_pos_weight"] = scale_pos_weight

    model = XGBClassifier(**params)

    model.fit(
        x_train,
        y_train,
        eval_set=[(x_train, y_train), (x_valid, y_valid)],
        verbose=False
    )

    train_prob = model.predict_proba(x_train)[:, 1]
    valid_prob = model.predict_proba(x_valid)[:, 1]
    test_prob  = model.predict_proba(x_test)[:, 1]

    # default threshold metrics
    train_default = evaluate_predictions(y_train, train_prob, PREDICTION_THRESHOLD)
    valid_default = evaluate_predictions(y_valid, valid_prob, PREDICTION_THRESHOLD)
    test_default  = evaluate_predictions(y_test, test_prob, PREDICTION_THRESHOLD)

    default_metrics_df = pd.DataFrame([
        {"split": "train", **train_default},
        {"split": "valid", **valid_default},
        {"split": "test",  **test_default},
    ])
    default_metrics_df.to_csv(os.path.join(exp_dir, "metrics_default_threshold.csv"), index=False)

    # best threshold on validation by F1
    valid_scan_df = scan_thresholds(y_valid, valid_prob)
    valid_scan_df.to_csv(os.path.join(exp_dir, "valid_threshold_scan.csv"), index=False)

    best_idx = valid_scan_df["f1"].idxmax()
    best_threshold = float(valid_scan_df.loc[best_idx, "threshold"])

    train_best = evaluate_predictions(y_train, train_prob, best_threshold)
    valid_best = evaluate_predictions(y_valid, valid_prob, best_threshold)
    test_best  = evaluate_predictions(y_test, test_prob, best_threshold)

    best_metrics_df = pd.DataFrame([
        {"split": "train", **train_best},
        {"split": "valid", **valid_best},
        {"split": "test",  **test_best},
    ])
    best_metrics_df.to_csv(os.path.join(exp_dir, "metrics_best_valid_threshold.csv"), index=False)

    # feature importance
    feat_imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    feat_imp.to_csv(os.path.join(exp_dir, "feature_importance.csv"), index=False)

    # save model package
    joblib.dump({
        "model": model,
        "feature_columns": feature_cols,
        "default_threshold": PREDICTION_THRESHOLD,
        "best_valid_threshold": best_threshold,
        "xgb_params": params,
        "experiment_name": exp_name,
    }, os.path.join(exp_dir, "model.pkl"))

    # save metadata
    save_json({
        "experiment_name": exp_name,
        "num_features": len(feature_cols),
        "feature_columns": feature_cols,
        "scale_pos_weight": scale_pos_weight,
        "best_valid_threshold": best_threshold,
    }, os.path.join(exp_dir, "experiment_meta.json"))

    # compact summary row
    summary = {
        "experiment": exp_name,
        "num_features": len(feature_cols),
        "best_valid_threshold": best_threshold,

        "train_f1_default": train_default["f1"],
        "valid_f1_default": valid_default["f1"],
        "test_f1_default": test_default["f1"],

        "train_auc_default": train_default["roc_auc"],
        "valid_auc_default": valid_default["roc_auc"],
        "test_auc_default": test_default["roc_auc"],

        "train_f1_best": train_best["f1"],
        "valid_f1_best": valid_best["f1"],
        "test_f1_best": test_best["f1"],

        "train_auc_best": train_best["roc_auc"],
        "valid_auc_best": valid_best["roc_auc"],
        "test_auc_best": test_best["roc_auc"],

        "valid_precision_best": valid_best["precision"],
        "valid_recall_best": valid_best["recall"],
        "test_precision_best": test_best["precision"],
        "test_recall_best": test_best["recall"],

        "train_valid_f1_gap_best": train_best["f1"] - valid_best["f1"],
        "valid_test_f1_gap_best": valid_best["f1"] - test_best["f1"],
    }

    print(f"[DONE] {exp_name}")
    print(f"  num_features={len(feature_cols)}, best_valid_threshold={best_threshold:.2f}")
    print(f"  valid_f1_best={valid_best['f1']:.4f}, test_f1_best={test_best['f1']:.4f}")
    print(f"  valid_auc_best={valid_best['roc_auc']:.4f}, test_auc_best={test_best['roc_auc']:.4f}")

    return summary


# =========================================================
# MAIN
# =========================================================

def main():
    ensure_output_dir(OUTPUT_DIR)

    print("=========================================================")
    print("Downloading benchmark data...")
    print("=========================================================")
    benchmark_raw = download_symbol(BENCHMARK_SYMBOL, DATA_START, DATA_END)
    benchmark_features = add_basic_indicators(benchmark_raw)

    print("=========================================================")
    print("Downloading and processing symbols...")
    print("=========================================================")
    all_frames = []

    for symbol in INDEX_SYMBOLS:
        print(f"Processing {symbol} ...")
        raw = download_symbol(symbol, DATA_START, DATA_END)
        feat_df = build_features_for_symbol(raw, benchmark_features)
        all_frames.append(feat_df)

    full_df = pd.concat(all_frames, axis=0).sort_values(["date", "symbol"]).reset_index(drop=True)

    # keep only candidate breakout rows
    model_df = full_df[full_df["candidate_breakout"] == 1].copy()
    model_df = model_df.dropna(subset=["date", "symbol", "label"]).copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan)

    train_df, valid_df, test_df = split_dataset_by_date(model_df)

    # final test only on target symbol
    test_df = test_df[test_df["symbol"] == FINAL_TEST_SYMBOL].copy()

    print("=========================================================")
    print("Dataset summary")
    print("=========================================================")
    summarise_dataset("TRAIN", train_df)
    summarise_dataset("VALID", valid_df)
    summarise_dataset(f"TEST({FINAL_TEST_SYMBOL})", test_df)

    print("\nSymbol distribution:")
    print("TRAIN:")
    print(train_df["symbol"].value_counts().to_string())
    print("\nVALID:")
    print(valid_df["symbol"].value_counts().to_string())
    print(f"\nTEST({FINAL_TEST_SYMBOL} only):")
    print(test_df["symbol"].value_counts().to_string())

    # save dataset snapshot
    model_df.to_csv(os.path.join(OUTPUT_DIR, "all_candidate_breakouts.csv"), index=False)

    print("\n=========================================================")
    print("Running compact experiments...")
    print("=========================================================")

    save_json(
        {k: deduplicate_features(v) for k, v in EXPERIMENTS.items()},
        os.path.join(OUTPUT_DIR, "experiment_feature_map.json")
    )

    experiment_rows = []

    for i, (exp_name, feature_cols) in enumerate(EXPERIMENTS.items(), start=1):
        print(f"\n[{i}/{len(EXPERIMENTS)}] Running {exp_name} ...")
        row = run_single_experiment(
            exp_name=exp_name,
            feature_cols=deduplicate_features(feature_cols),
            train_df=train_df,
            valid_df=valid_df,
            test_df=test_df,
            output_root=OUTPUT_DIR
        )
        experiment_rows.append(row)

    results_df = pd.DataFrame(experiment_rows)

    # sort by valid F1 first, then test F1, then AUC
    results_df = results_df.sort_values(
        by=["valid_f1_best", "test_f1_best", "valid_auc_best", "test_auc_best"],
        ascending=False
    ).reset_index(drop=True)

    results_path = os.path.join(OUTPUT_DIR, "experiment_summary.csv")
    results_df.to_csv(results_path, index=False)

    print("\n=========================================================")
    print("Experiment summary (sorted)")
    print("=========================================================")
    print(results_df.to_string(index=False))

    print("\nSaved to:")
    print(OUTPUT_DIR)
    print(results_path)

    print("\n=========================================================")
    print("Next step")
    print("=========================================================")
    print("Compare the 4 compact experiments and keep only the best 1-2 lines for the next round.")


if __name__ == "__main__":
    main()