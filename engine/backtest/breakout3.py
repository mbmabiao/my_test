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
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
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
OUTPUT_DIR = "./breakout_refined_with_volume_results"

# ---------------------------------------------------------
# Breakout label settings
# ---------------------------------------------------------
BREAKOUT_WINDOW = 20
LOOKAHEAD_DAYS = 5
HOLD_DAYS_FOR_FAILURE_CHECK = 3

UPSIDE_ATR_MULTIPLE = 1.2
DOWNSIDE_ATR_MULTIPLE = 0.6

# ---------------------------------------------------------
# Threshold scan
# ---------------------------------------------------------
PREDICTION_THRESHOLD = 0.50
BEST_THRESHOLD_GRID = np.arange(0.30, 0.81, 0.05)

# ---------------------------------------------------------
# Model settings
# ---------------------------------------------------------
RANDOM_STATE = 42

XGB_PARAMS = {
    "n_estimators": 240,
    "max_depth": 2,
    "learning_rate": 0.03,
    "subsample": 0.75,
    "colsample_bytree": 0.75,
    "reg_alpha": 1.0,
    "reg_lambda": 6.0,
    "min_child_weight": 15,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": 4,
    "tree_method": "hist",
}

# =========================================================
# FEATURE GROUPS
# =========================================================

BREAKOUT_MINIMAL = [
    "breakout_pct_high_20",
    "is_close_breakout_20",
    "dist_to_high_20",
]

RELATIVE_STRENGTH = [
    "rs_5_vs_benchmark",
    "rs_20_vs_benchmark",
    "rs_60_vs_benchmark",
    "relative_price_to_benchmark",
    "bm_close_to_ma20",
    "bm_close_to_ma60",
]

TREND_CONTEXT = [
    "close_to_ma10",
    "close_to_ma20",
    "close_to_ma60",
    "close_to_ma120",
    "ma5_to_ma20",
    "ma10_to_ma20",
    "ma20_to_ma60",
    "slope_ma10",
    "slope_ma20",
    "slope_ma60",
]

MACRO_EVENT_PROXY = [
    "is_month_start_3d",
    "is_month_end_3d",
    "is_quarter_end_5d",
    "is_opex_week_proxy",
    "bm_gap_abs_zscore_60",
    "vix_spike_event",
    "benchmark_stress_event",
    "macro_event_proxy_score",
]

# New: volume factor pack
VOLUME_CONFIRMATION = [
    "vol_ratio_20",
    "vol_zscore_20",
    "vol_trend_5",
    "vol_spike_1",
    "price_vol_confirm",
    "is_volume_confirmed_breakout",
]

EXPERIMENTS = OrderedDict({
    "relative_strength_only": RELATIVE_STRENGTH,

    "relative_strength_plus_trend": (
        RELATIVE_STRENGTH + TREND_CONTEXT
    ),

    "relative_strength_plus_macro": (
        RELATIVE_STRENGTH + MACRO_EVENT_PROXY
    ),

    "relative_strength_plus_trend_plus_macro": (
        RELATIVE_STRENGTH + TREND_CONTEXT + MACRO_EVENT_PROXY
    ),

    "refined_core_with_breakout_anchor": (
        BREAKOUT_MINIMAL + RELATIVE_STRENGTH + TREND_CONTEXT + MACRO_EVENT_PROXY
    ),

    "refined_core_plus_volume": (
        BREAKOUT_MINIMAL + RELATIVE_STRENGTH + TREND_CONTEXT + VOLUME_CONFIRMATION
    ),

    "refined_core_plus_volume_plus_macro": (
        BREAKOUT_MINIMAL + RELATIVE_STRENGTH + TREND_CONTEXT + VOLUME_CONFIRMATION + MACRO_EVENT_PROXY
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


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean_ = series.rolling(window, min_periods=window).mean()
    std_ = series.rolling(window, min_periods=window).std()
    return safe_div(series - mean_, std_)


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def save_confusion_matrix_outputs(
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
    split_name: str,
    output_dir: str
) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    cm_df = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["actual_0", "actual_1"],
        columns=["pred_0", "pred_1"]
    )
    cm_df.to_csv(os.path.join(output_dir, f"confusion_matrix_{split_name}.csv"))

    total = tn + fp + fn + tp
    pred_pos = fp + tp
    pred_neg = tn + fn
    actual_pos = fn + tp
    actual_neg = tn + fp

    summary = {
        f"{split_name}_tn": int(tn),
        f"{split_name}_fp": int(fp),
        f"{split_name}_fn": int(fn),
        f"{split_name}_tp": int(tp),
        f"{split_name}_pred_pos": int(pred_pos),
        f"{split_name}_pred_neg": int(pred_neg),
        f"{split_name}_actual_pos": int(actual_pos),
        f"{split_name}_actual_neg": int(actual_neg),
        f"{split_name}_pred_pos_rate": float(pred_pos / total) if total > 0 else np.nan,
    }

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm_df.values, interpolation="nearest")
    ax.set_title(f"Confusion Matrix - {split_name}")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred_0", "pred_1"])
    ax.set_yticklabels(["actual_0", "actual_1"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_df.values[i, j]}", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"confusion_matrix_{split_name}.png"), dpi=150)
    plt.close(fig)

    return summary


# =========================================================
# DATA
# =========================================================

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
    return tr.rolling(period, min_periods=period).mean()


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def add_basic_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    d["ret_1"] = d["Close"].pct_change()
    d["ret_5"] = d["Close"].pct_change(5)
    d["ret_20"] = d["Close"].pct_change(20)
    d["ret_60"] = d["Close"].pct_change(60)

    for w in [5, 10, 20, 60, 120]:
        d[f"ma{w}"] = d["Close"].rolling(w, min_periods=w).mean()

    for w in [10, 20, 60, 120]:
        d[f"rolling_high_{w}"] = d["High"].shift(1).rolling(w, min_periods=w).max()
        d[f"rolling_low_{w}"] = d["Low"].shift(1).rolling(w, min_periods=w).min()

    d["atr14"] = compute_atr(d, 14)
    d["std_ret_20"] = d["ret_1"].rolling(20, min_periods=20).std()

    # volume base stats
    d["vol_ma_5"] = d["Volume"].rolling(5, min_periods=5).mean()
    d["vol_ma_20"] = d["Volume"].rolling(20, min_periods=20).mean()
    d["vol_std_20"] = d["Volume"].rolling(20, min_periods=20).std()

    return d


def add_breakout_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    d["breakout_pct_high_20"] = safe_div(d["Close"], d["rolling_high_20"]) - 1.0
    d["is_close_breakout_20"] = (d["Close"] > d["rolling_high_20"]).astype(int)
    d["dist_to_high_20"] = safe_div(d["Close"], d["rolling_high_20"]) - 1.0

    return d


def add_trend_context_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    d["close_to_ma10"] = safe_div(d["Close"], d["ma10"]) - 1.0
    d["close_to_ma20"] = safe_div(d["Close"], d["ma20"]) - 1.0
    d["close_to_ma60"] = safe_div(d["Close"], d["ma60"]) - 1.0
    d["close_to_ma120"] = safe_div(d["Close"], d["ma120"]) - 1.0

    d["ma5_to_ma20"] = safe_div(d["ma5"], d["ma20"]) - 1.0
    d["ma10_to_ma20"] = safe_div(d["ma10"], d["ma20"]) - 1.0
    d["ma20_to_ma60"] = safe_div(d["ma20"], d["ma60"]) - 1.0

    d["slope_ma10"] = safe_div(d["ma10"], d["ma10"].shift(5)) - 1.0
    d["slope_ma20"] = safe_div(d["ma20"], d["ma20"].shift(5)) - 1.0
    d["slope_ma60"] = safe_div(d["ma60"], d["ma60"].shift(5)) - 1.0

    return d


def add_volume_confirmation_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    d["vol_ratio_20"] = safe_div(d["Volume"], d["vol_ma_20"])
    d["vol_zscore_20"] = safe_div(d["Volume"] - d["vol_ma_20"], d["vol_std_20"])

    d["vol_trend_5"] = safe_div(d["vol_ma_5"], d["vol_ma_20"]) - 1.0
    d["vol_spike_1"] = safe_div(d["Volume"], d["Volume"].shift(1)) - 1.0

    d["price_vol_confirm"] = d["ret_1"] * d["vol_ratio_20"]

    d["is_volume_confirmed_breakout"] = (
        (d["is_close_breakout_20"] == 1) &
        (d["vol_ratio_20"] > 1.2)
    ).astype(int)

    return d


def add_relative_strength_and_benchmark_features(
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame
) -> pd.DataFrame:
    d = df.copy()
    bm = benchmark_df.copy()

    bm_cols = [
        "Open", "Close", "ret_1", "ret_5", "ret_20", "ret_60",
        "ma20", "ma60", "atr14", "std_ret_20"
    ]
    bm = bm[bm_cols].rename(columns={
        "Open": "bm_open",
        "Close": "bm_close",
        "ret_1": "bm_ret_1",
        "ret_5": "bm_ret_5",
        "ret_20": "bm_ret_20",
        "ret_60": "bm_ret_60",
        "ma20": "bm_ma20",
        "ma60": "bm_ma60",
        "atr14": "bm_atr14",
        "std_ret_20": "bm_std_ret_20",
    })

    d = d.join(bm, how="left")

    d["rs_5_vs_benchmark"] = d["ret_5"] - d["bm_ret_5"]
    d["rs_20_vs_benchmark"] = d["ret_20"] - d["bm_ret_20"]
    d["rs_60_vs_benchmark"] = d["ret_60"] - d["bm_ret_60"]
    d["relative_price_to_benchmark"] = safe_div(d["Close"], d["bm_close"])

    d["bm_close_to_ma20"] = safe_div(d["bm_close"], d["bm_ma20"]) - 1.0
    d["bm_close_to_ma60"] = safe_div(d["bm_close"], d["bm_ma60"]) - 1.0

    d["bm_return_1"] = d["bm_ret_1"]
    d["bm_gap_ret_1"] = safe_div(d["bm_open"], d["bm_close"].shift(1)) - 1.0

    return d


def add_macro_event_proxy_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    idx = pd.DatetimeIndex(d.index)

    day = idx.day
    weekday = idx.weekday
    month = idx.month
    month_end_day = pd.Series(idx.days_in_month, index=d.index)

    d["is_month_start_3d"] = (day <= 3).astype(int)
    d["is_month_end_3d"] = ((month_end_day - day) < 3).astype(int)

    is_q_end_month = pd.Series(month, index=d.index).isin([3, 6, 9, 12]).astype(int)
    d["is_quarter_end_5d"] = (((month_end_day - day) < 5).astype(int) * is_q_end_month)

    is_third_friday_week = ((day >= 15) & (day <= 21)).astype(int)
    is_weekday = pd.Series(weekday, index=d.index).isin([0, 1, 2, 3, 4]).astype(int)
    d["is_opex_week_proxy"] = is_third_friday_week * is_weekday

    d["bm_gap_abs_zscore_60"] = rolling_zscore(d["bm_gap_ret_1"].abs(), 60)

    d["vix_spike_event"] = (
        d["bm_return_1"].abs() > d["bm_return_1"].abs().rolling(60, min_periods=60).quantile(0.90)
    ).astype(int)

    d["benchmark_stress_event"] = (
        d["bm_return_1"].abs() > d["bm_return_1"].abs().rolling(60, min_periods=60).quantile(0.80)
    ).astype(int)

    d["macro_event_proxy_score"] = (
        1.0 * d["vix_spike_event"]
        + 1.0 * d["benchmark_stress_event"]
        + 0.5 * d["is_opex_week_proxy"]
        + 0.3 * d["is_month_end_3d"]
        + 0.3 * d["is_quarter_end_5d"]
    )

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
    d = add_trend_context_features(d)
    d = add_volume_confirmation_features(d)
    d = add_relative_strength_and_benchmark_features(d, benchmark_features_df)
    d = add_macro_event_proxy_features(d)
    d = generate_valid_breakout_label(d)
    return d


# =========================================================
# DATA SPLIT / PREP
# =========================================================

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


def summarise_dataset(name: str, df: pd.DataFrame) -> None:
    total = len(df)
    pos = int(df["label"].sum()) if "label" in df.columns else 0
    neg = total - pos
    rate = pos / total if total > 0 else 0.0
    print(f"{name}: rows={total}, pos={pos}, neg={neg}, pos_rate={rate:.4f}")


# =========================================================
# EVALUATION
# =========================================================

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


def evaluate_forward_trading_stats(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
    prob_col_name: str = "pred_prob"
) -> Dict[str, float]:
    tmp = df.copy()
    tmp[prob_col_name] = y_prob
    tmp["pred"] = (tmp[prob_col_name] >= threshold).astype(int)

    pred_df = tmp[tmp["pred"] == 1].copy()

    stats = {
        "pred_count": int(len(pred_df)),
        "pred_rate": float(len(pred_df) / len(tmp)) if len(tmp) > 0 else np.nan,
        "avg_future_upside_pct_pred": np.nan,
        "avg_future_hold_drawdown_pct_pred": np.nan,
        "avg_label_pred": np.nan,
    }

    if len(pred_df) > 0:
        stats["avg_future_upside_pct_pred"] = float(pred_df["future_upside_pct_from_close"].mean())
        stats["avg_future_hold_drawdown_pct_pred"] = float(pred_df["future_hold_drawdown_pct_from_breakout"].mean())
        stats["avg_label_pred"] = float(pred_df["label"].mean())

    return stats


# =========================================================
# TRAIN / EVAL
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

    train_default = evaluate_predictions(y_train, train_prob, PREDICTION_THRESHOLD)
    valid_default = evaluate_predictions(y_valid, valid_prob, PREDICTION_THRESHOLD)
    test_default  = evaluate_predictions(y_test, test_prob, PREDICTION_THRESHOLD)

    valid_scan_df = scan_thresholds(y_valid, valid_prob)
    valid_scan_df.to_csv(os.path.join(exp_dir, "valid_threshold_scan.csv"), index=False)

    best_idx = valid_scan_df["f1"].idxmax()
    best_threshold = float(valid_scan_df.loc[best_idx, "threshold"])

    train_best = evaluate_predictions(y_train, train_prob, best_threshold)
    valid_best = evaluate_predictions(y_valid, valid_prob, best_threshold)
    test_best  = evaluate_predictions(y_test, test_prob, best_threshold)

    train_trade_best = evaluate_forward_trading_stats(train_df, train_prob, best_threshold)
    valid_trade_best = evaluate_forward_trading_stats(valid_df, valid_prob, best_threshold)
    test_trade_best  = evaluate_forward_trading_stats(test_df, test_prob, best_threshold)

    train_cm_summary = save_confusion_matrix_outputs(
        y_true=y_train,
        y_prob=train_prob,
        threshold=best_threshold,
        split_name="train",
        output_dir=exp_dir
    )
    valid_cm_summary = save_confusion_matrix_outputs(
        y_true=y_valid,
        y_prob=valid_prob,
        threshold=best_threshold,
        split_name="valid",
        output_dir=exp_dir
    )
    test_cm_summary = save_confusion_matrix_outputs(
        y_true=y_test,
        y_prob=test_prob,
        threshold=best_threshold,
        split_name="test",
        output_dir=exp_dir
    )

    default_metrics_df = pd.DataFrame([
        {"split": "train", **train_default},
        {"split": "valid", **valid_default},
        {"split": "test",  **test_default},
    ])
    default_metrics_df.to_csv(os.path.join(exp_dir, "metrics_default_threshold.csv"), index=False)

    best_metrics_df = pd.DataFrame([
        {"split": "train", **train_best, **train_trade_best, **train_cm_summary},
        {"split": "valid", **valid_best, **valid_trade_best, **valid_cm_summary},
        {"split": "test",  **test_best,  **test_trade_best,  **test_cm_summary},
    ])
    best_metrics_df.to_csv(os.path.join(exp_dir, "metrics_best_valid_threshold.csv"), index=False)

    feat_imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    feat_imp.to_csv(os.path.join(exp_dir, "feature_importance.csv"), index=False)

    pred_valid = valid_df[[
        "date", "symbol", "label",
        "future_upside_pct_from_close",
        "future_hold_drawdown_pct_from_breakout"
    ]].copy()
    pred_valid["pred_prob"] = valid_prob
    pred_valid["pred_best"] = (valid_prob >= best_threshold).astype(int)
    pred_valid.to_csv(os.path.join(exp_dir, "valid_predictions.csv"), index=False)

    pred_test = test_df[[
        "date", "symbol", "label",
        "future_upside_pct_from_close",
        "future_hold_drawdown_pct_from_breakout"
    ]].copy()
    pred_test["pred_prob"] = test_prob
    pred_test["pred_best"] = (test_prob >= best_threshold).astype(int)
    pred_test.to_csv(os.path.join(exp_dir, "test_predictions.csv"), index=False)

    joblib.dump({
        "model": model,
        "feature_columns": feature_cols,
        "default_threshold": PREDICTION_THRESHOLD,
        "best_valid_threshold": best_threshold,
        "xgb_params": params,
        "experiment_name": exp_name,
    }, os.path.join(exp_dir, "model.pkl"))

    save_json({
        "experiment_name": exp_name,
        "num_features": len(feature_cols),
        "feature_columns": feature_cols,
        "scale_pos_weight": scale_pos_weight,
        "best_valid_threshold": best_threshold,
    }, os.path.join(exp_dir, "experiment_meta.json"))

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

        "train_pr_auc_best": train_best["pr_auc"],
        "valid_pr_auc_best": valid_best["pr_auc"],
        "test_pr_auc_best": test_best["pr_auc"],

        "valid_precision_best": valid_best["precision"],
        "valid_recall_best": valid_best["recall"],
        "test_precision_best": test_best["precision"],
        "test_recall_best": test_best["recall"],

        "valid_avg_future_upside_pct_pred_best": valid_trade_best["avg_future_upside_pct_pred"],
        "test_avg_future_upside_pct_pred_best": test_trade_best["avg_future_upside_pct_pred"],
        "valid_avg_hold_drawdown_pct_pred_best": valid_trade_best["avg_future_hold_drawdown_pct_pred"],
        "test_avg_hold_drawdown_pct_pred_best": test_trade_best["avg_future_hold_drawdown_pct_pred"],

        "train_valid_f1_gap_best": train_best["f1"] - valid_best["f1"],
        "valid_test_f1_gap_best": valid_best["f1"] - test_best["f1"],

        "valid_tn": valid_best["tn"],
        "valid_fp": valid_best["fp"],
        "valid_fn": valid_best["fn"],
        "valid_tp": valid_best["tp"],

        "test_tn": test_best["tn"],
        "test_fp": test_best["fp"],
        "test_fn": test_best["fn"],
        "test_tp": test_best["tp"],

        "valid_pred_pos": valid_cm_summary["valid_pred_pos"],
        "test_pred_pos": test_cm_summary["test_pred_pos"],
        "valid_pred_pos_rate": valid_cm_summary["valid_pred_pos_rate"],
        "test_pred_pos_rate": test_cm_summary["test_pred_pos_rate"],
    }

    print(f"[DONE] {exp_name}")
    print(
        f"  valid_f1_best={summary['valid_f1_best']:.4f}, "
        f"test_f1_best={summary['test_f1_best']:.4f}, "
        f"valid_auc_best={summary['valid_auc_best']:.4f}, "
        f"test_auc_best={summary['test_auc_best']:.4f}"
    )
    print(
        f"  valid_cm=[[{summary['valid_tn']}, {summary['valid_fp']}], "
        f"[{summary['valid_fn']}, {summary['valid_tp']}]]"
    )
    print(
        f"  test_cm=[[{summary['test_tn']}, {summary['test_fp']}], "
        f"[{summary['test_fn']}, {summary['test_tp']}]]"
    )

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
        feat_df = build_features_for_symbol(
            raw_df=raw,
            benchmark_features_df=benchmark_features
        )
        all_frames.append(feat_df)

    full_df = pd.concat(all_frames, axis=0).sort_values(["date", "symbol"]).reset_index(drop=True)

    model_df = full_df[full_df["candidate_breakout"] == 1].copy()
    model_df = model_df.dropna(subset=["date", "symbol", "label"]).copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan)

    train_df, valid_df, test_df = split_dataset_by_date(model_df)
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

    model_df.to_csv(os.path.join(OUTPUT_DIR, "all_candidate_breakouts.csv"), index=False)

    save_json(
        {k: deduplicate_features(v) for k, v in EXPERIMENTS.items()},
        os.path.join(OUTPUT_DIR, "experiment_feature_map.json")
    )

    print("\n=========================================================")
    print("Running refined experiments with volume...")
    print("=========================================================")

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

    results_df = results_df.sort_values(
        by=[
            "valid_f1_best",
            "valid_auc_best",
            "test_f1_best",
            "test_auc_best",
            "test_avg_future_upside_pct_pred_best",
        ],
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
    print("Compare:")
    print("1) refined_core_with_breakout_anchor")
    print("2) refined_core_plus_volume")
    print("3) refined_core_plus_volume_plus_macro")
    print("If volume helps precision and reduces false positives, keep it.")


if __name__ == "__main__":
    main()