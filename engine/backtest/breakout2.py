import warnings
warnings.filterwarnings("ignore")

import os
import json
from typing import List, Dict, Tuple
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
# Cross-asset symbols
# ---------------------------------------------------------
CROSS_ASSET_SYMBOLS = OrderedDict({
    "vix": "^VIX",
    "dollar": "UUP",
    "bonds": "TLT",
    "gold": "GLD",
    "oil": "USO",
    "tech": "QQQ",
    "small": "IWM",
    "financials": "XLF",
    "semis": "SMH",
})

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
OUTPUT_DIR = "./breakout_feature_screening_results"

# ---------------------------------------------------------
# Label settings
# ---------------------------------------------------------
BREAKOUT_WINDOW = 20
LOOKAHEAD_DAYS = 5
HOLD_DAYS_FOR_FAILURE_CHECK = 3

UPSIDE_ATR_MULTIPLE = 1.2
DOWNSIDE_ATR_MULTIPLE = 0.6

# ---------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------
PREDICTION_THRESHOLD = 0.50
BEST_THRESHOLD_GRID = np.arange(0.30, 0.81, 0.05)

# ---------------------------------------------------------
# Research objective
# "valid_f1" / "valid_auc" / "valid_pr_auc"
# ---------------------------------------------------------
PRIMARY_SELECTION_METRIC = "valid_f1"

# ---------------------------------------------------------
# Run modes
# ---------------------------------------------------------
RUN_SINGLE_FEATURE_TESTS = True
RUN_GROUP_TESTS = True
RUN_ABLATION_TESTS = True
RUN_FORWARD_SELECTION = True

MAX_FORWARD_STEPS = 8
MIN_VALID_IMPROVEMENT = 0.002

# ---------------------------------------------------------
# Model settings
# ---------------------------------------------------------
RANDOM_STATE = 42

XGB_PARAMS = {
    "n_estimators": 250,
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


def rolling_percentile_rank(series: pd.Series, window: int) -> pd.Series:
    def _rank_last(x):
        s = pd.Series(x)
        return s.rank(pct=True).iloc[-1]
    return series.rolling(window, min_periods=window).apply(_rank_last, raw=False)


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean_ = series.rolling(window, min_periods=window).mean()
    std_ = series.rolling(window, min_periods=window).std()
    return safe_div(series - mean_, std_)


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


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

    # returns
    d["ret_1"] = d["Close"].pct_change()
    d["ret_3"] = d["Close"].pct_change(3)
    d["ret_5"] = d["Close"].pct_change(5)
    d["ret_10"] = d["Close"].pct_change(10)
    d["ret_20"] = d["Close"].pct_change(20)
    d["ret_60"] = d["Close"].pct_change(60)

    # moving averages
    for w in [5, 10, 20, 60, 120]:
        d[f"ma{w}"] = d["Close"].rolling(w, min_periods=w).mean()

    # rolling highs/lows using only prior bars
    for w in [10, 20, 60, 120]:
        d[f"rolling_high_{w}"] = d["High"].shift(1).rolling(w, min_periods=w).max()
        d[f"rolling_low_{w}"] = d["Low"].shift(1).rolling(w, min_periods=w).min()

    # ATR
    d["atr5"] = compute_atr(d, 5)
    d["atr14"] = compute_atr(d, 14)
    d["atr20"] = compute_atr(d, 20)

    # realised vol
    d["std_ret_5"] = d["ret_1"].rolling(5, min_periods=5).std()
    d["std_ret_10"] = d["ret_1"].rolling(10, min_periods=10).std()
    d["std_ret_20"] = d["ret_1"].rolling(20, min_periods=20).std()
    d["std_ret_60"] = d["ret_1"].rolling(60, min_periods=60).std()

    # rolling ranges
    d["range_5"] = safe_div(
        d["High"].rolling(5, min_periods=5).max() - d["Low"].rolling(5, min_periods=5).min(),
        d["Close"]
    )
    d["range_10"] = safe_div(
        d["High"].rolling(10, min_periods=10).max() - d["Low"].rolling(10, min_periods=10).min(),
        d["Close"]
    )
    d["range_20"] = safe_div(
        d["High"].rolling(20, min_periods=20).max() - d["Low"].rolling(20, min_periods=20).min(),
        d["Close"]
    )

    # Bollinger width
    bb_mid = d["Close"].rolling(20, min_periods=20).mean()
    bb_std = d["Close"].rolling(20, min_periods=20).std()
    bb_up = bb_mid + 2 * bb_std
    bb_dn = bb_mid - 2 * bb_std
    d["bb_width"] = safe_div(bb_up - bb_dn, bb_mid)

    # volume stats
    d["vol_ma_5"] = d["Volume"].rolling(5, min_periods=5).mean()
    d["vol_ma_20"] = d["Volume"].rolling(20, min_periods=20).mean()
    d["vol_std_20"] = d["Volume"].rolling(20, min_periods=20).std()

    return d


def add_breakout_and_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # breakout magnitude
    d["breakout_pct_high_10"] = safe_div(d["Close"], d["rolling_high_10"]) - 1.0
    d["breakout_pct_high_20"] = safe_div(d["Close"], d["rolling_high_20"]) - 1.0
    d["breakout_pct_high_60"] = safe_div(d["Close"], d["rolling_high_60"]) - 1.0
    d["breakout_pct_high_120"] = safe_div(d["Close"], d["rolling_high_120"]) - 1.0

    # breakout flags
    d["is_close_breakout_10"] = (d["Close"] > d["rolling_high_10"]).astype(int)
    d["is_close_breakout_20"] = (d["Close"] > d["rolling_high_20"]).astype(int)
    d["is_close_breakout_60"] = (d["Close"] > d["rolling_high_60"]).astype(int)
    d["is_close_breakout_120"] = (d["Close"] > d["rolling_high_120"]).astype(int)

    # distance to highs
    d["dist_to_high_10"] = safe_div(d["Close"], d["rolling_high_10"]) - 1.0
    d["dist_to_high_20"] = safe_div(d["Close"], d["rolling_high_20"]) - 1.0
    d["dist_to_high_60"] = safe_div(d["Close"], d["rolling_high_60"]) - 1.0

    # distance from lows
    d["dist_to_low_20"] = safe_div(d["Close"], d["rolling_low_20"]) - 1.0

    # volume confirmation
    d["vol_ratio_5"] = safe_div(d["Volume"], d["vol_ma_5"])
    d["vol_ratio_20"] = safe_div(d["Volume"], d["vol_ma_20"])
    d["vol_zscore_20"] = safe_div(d["Volume"] - d["vol_ma_20"], d["vol_std_20"])
    d["is_volume_confirmed_breakout"] = (
        (d["is_close_breakout_20"] == 1) & (d["vol_ratio_20"] > 1.2)
    ).astype(int)

    # trend context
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

    # breakout candle quality
    d["breakout_close_strength"] = d["close_pos"] * d["is_close_breakout_20"]
    d["breakout_body_strength"] = d["body_pct"] * d["is_close_breakout_20"]
    d["breakout_upper_wick_penalty"] = d["upper_wick_pct"] * d["is_close_breakout_20"]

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

    # relative strength
    d["rs_5_vs_benchmark"] = d["ret_5"] - d["bm_ret_5"]
    d["rs_20_vs_benchmark"] = d["ret_20"] - d["bm_ret_20"]
    d["rs_60_vs_benchmark"] = d["ret_60"] - d["bm_ret_60"]
    d["relative_price_to_benchmark"] = safe_div(d["Close"], d["bm_close"])

    # benchmark regime
    d["bm_close_to_ma20"] = safe_div(d["bm_close"], d["bm_ma20"]) - 1.0
    d["bm_close_to_ma60"] = safe_div(d["bm_close"], d["bm_ma60"]) - 1.0
    d["bm_return_1"] = d["bm_ret_1"]
    d["bm_return_5"] = d["bm_ret_5"]
    d["bm_return_20"] = d["bm_ret_20"]
    d["bm_atr_ratio"] = safe_div(d["bm_atr14"], d["bm_close"])

    # benchmark gap / shock
    d["bm_gap_ret_1"] = safe_div(d["bm_open"], d["bm_close"].shift(1)) - 1.0

    return d


def build_cross_asset_feature_frame(start: str, end: str) -> pd.DataFrame:
    frames = []

    for name, symbol in CROSS_ASSET_SYMBOLS.items():
        try:
            raw = download_symbol(symbol, start, end)
            d = raw.copy()

            d[f"{name}_ret_1"] = d["Close"].pct_change()
            d[f"{name}_ret_5"] = d["Close"].pct_change(5)
            d[f"{name}_ret_20"] = d["Close"].pct_change(20)
            d[f"{name}_ma20"] = d["Close"].rolling(20, min_periods=20).mean()
            d[f"{name}_close_to_ma20"] = safe_div(d["Close"], d[f"{name}_ma20"]) - 1.0
            d[f"{name}_atr14"] = compute_atr(d, 14)
            d[f"{name}_atr_ratio"] = safe_div(d[f"{name}_atr14"], d["Close"])

            keep_cols = [
                f"{name}_ret_1",
                f"{name}_ret_5",
                f"{name}_ret_20",
                f"{name}_close_to_ma20",
                f"{name}_atr_ratio",
            ]
            frames.append(d[keep_cols].copy())
            print(f"[OK] cross-asset: {symbol} as {name}")
        except Exception as e:
            print(f"[WARN] cross-asset skipped: {symbol} ({name}) -> {e}")

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, axis=1).sort_index()


def add_cross_asset_confirmation_features(
    df: pd.DataFrame,
    cross_asset_df: pd.DataFrame
) -> pd.DataFrame:
    d = df.copy()

    if cross_asset_df is None or cross_asset_df.empty:
        fallback_cols = [
            "vix_ret_5", "vix_close_to_ma20", "uup_ret_5", "tlt_ret_5",
            "gld_ret_5", "uso_ret_5", "qqq_ret_5", "iwm_ret_5",
            "xlf_ret_5", "smh_ret_5",
            "risk_on_confirmation_score", "growth_vs_defensive_5",
            "small_vs_bond_5", "equity_vs_dollar_5", "semis_vs_market_5",
            "financials_vs_market_5"
        ]
        for c in fallback_cols:
            d[c] = 0.0
        return d

    d = d.join(cross_asset_df, how="left")

    d["vix_ret_5"] = d.get("vix_ret_5", 0.0)
    d["vix_close_to_ma20"] = d.get("vix_close_to_ma20", 0.0)
    d["uup_ret_5"] = d.get("dollar_ret_5", 0.0)
    d["tlt_ret_5"] = d.get("bonds_ret_5", 0.0)
    d["gld_ret_5"] = d.get("gold_ret_5", 0.0)
    d["uso_ret_5"] = d.get("oil_ret_5", 0.0)
    d["qqq_ret_5"] = d.get("tech_ret_5", 0.0)
    d["iwm_ret_5"] = d.get("small_ret_5", 0.0)
    d["xlf_ret_5"] = d.get("financials_ret_5", 0.0)
    d["smh_ret_5"] = d.get("semis_ret_5", 0.0)

    d["growth_vs_defensive_5"] = d["qqq_ret_5"] - d["tlt_ret_5"]
    d["small_vs_bond_5"] = d["iwm_ret_5"] - d["tlt_ret_5"]
    d["equity_vs_dollar_5"] = d["bm_return_5"] - d["uup_ret_5"]
    d["semis_vs_market_5"] = d["smh_ret_5"] - d["bm_return_5"]
    d["financials_vs_market_5"] = d["xlf_ret_5"] - d["bm_return_5"]

    d["risk_on_confirmation_score"] = (
        1.5 * (-d["vix_ret_5"])
        + 1.0 * d["qqq_ret_5"]
        + 1.0 * d["iwm_ret_5"]
        + 0.8 * (-d["uup_ret_5"])
        + 0.5 * (-d["tlt_ret_5"])
        + 0.3 * d["uso_ret_5"]
        + 0.5 * d["smh_ret_5"]
    )

    return d


def add_volatility_regime_shift_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    d["atr_5_over_atr_20"] = safe_div(d["atr5"], d["atr20"]) - 1.0
    d["std_ret_5_over_20"] = safe_div(d["std_ret_5"], d["std_ret_20"]) - 1.0
    d["std_ret_10_over_60"] = safe_div(d["std_ret_10"], d["std_ret_60"]) - 1.0

    d["bb_width_percentile_120"] = rolling_percentile_rank(d["bb_width"], 120)
    d["atr_ratio_zscore_60"] = rolling_zscore(d["atr_ratio"], 60)

    d["vol_expansion_5d"] = safe_div(d["std_ret_5"], d["std_ret_5"].shift(5)) - 1.0
    d["range_expansion_5d"] = safe_div(d["range_5"], d["range_5"].shift(5)) - 1.0

    d["benchmark_vol_regime_shift"] = (
        1.2 * (safe_div(d["bm_atr_ratio"], d["bm_atr_ratio"].rolling(20, min_periods=20).mean()) - 1.0)
        + 0.8 * (safe_div(d["bm_return_1"].abs(), d["bm_return_1"].abs().rolling(20, min_periods=20).mean()) - 1.0)
    )

    d["compression_then_expansion_proxy"] = (
        (d["bb_width_percentile_120"] < 0.25).astype(int) *
        (d["vol_expansion_5d"] > 0).astype(int)
    )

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

    # benchmark stress / event proxies
    d["bm_gap_abs_zscore_60"] = rolling_zscore(d["bm_gap_ret_1"].abs(), 60)

    d["vix_spike_event"] = (
        (d.get("vix_ret_1", 0.0) > 0.08) |
        (d.get("vix_close_to_ma20", 0.0) > 0.10)
    ).astype(int)

    d["benchmark_stress_event"] = (
        (d["bm_return_1"].abs() > d["bm_return_1"].abs().rolling(60, min_periods=60).quantile(0.90))
    ).astype(int)

    d["macro_event_proxy_score"] = (
        1.2 * d["vix_spike_event"]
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
    benchmark_features_df: pd.DataFrame,
    cross_asset_df: pd.DataFrame
) -> pd.DataFrame:
    d = raw_df.copy()
    d = add_basic_indicators(d)
    d = add_breakout_and_price_action_features(d)
    d = add_relative_strength_and_benchmark_features(d, benchmark_features_df)
    d = add_cross_asset_confirmation_features(d, cross_asset_df)
    d = add_volatility_regime_shift_features(d)
    d = add_macro_event_proxy_features(d)
    d = generate_valid_breakout_label(d)
    return d


# =========================================================
# FEATURE GROUP DEFINITIONS
# =========================================================

FEATURE_GROUPS = OrderedDict({
    "breakout_core": [
        "breakout_pct_high_10",
        "breakout_pct_high_20",
        "is_close_breakout_20",
        "dist_to_high_20",
    ],

    "breakout_extended": [
        "breakout_pct_high_60",
        "breakout_pct_high_120",
        "is_close_breakout_60",
        "is_close_breakout_120",
        "dist_to_high_10",
        "dist_to_high_60",
        "dist_to_low_20",
    ],

    "volume_confirm": [
        "vol_ratio_5",
        "vol_ratio_20",
        "vol_zscore_20",
        "is_volume_confirmed_breakout",
    ],

    "trend_context": [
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
    ],

    "volatility_static": [
        "atr_ratio",
        "std_ret_10",
        "std_ret_20",
        "bb_width",
        "range_10",
        "range_20",
    ],

    "price_action_quality": [
        "body_pct",
        "upper_wick_pct",
        "lower_wick_pct",
        "close_pos",
        "is_bullish",
        "is_bullish_breakout",
        "breakout_close_strength",
        "breakout_body_strength",
        "breakout_upper_wick_penalty",
    ],

    "relative_strength": [
        "rs_5_vs_benchmark",
        "rs_20_vs_benchmark",
        "rs_60_vs_benchmark",
        "relative_price_to_benchmark",
        "bm_close_to_ma20",
        "bm_close_to_ma60",
    ],

    "vol_regime_shift": [
        "atr_5_over_atr_20",
        "std_ret_5_over_20",
        "std_ret_10_over_60",
        "bb_width_percentile_120",
        "atr_ratio_zscore_60",
        "vol_expansion_5d",
        "range_expansion_5d",
        "benchmark_vol_regime_shift",
        "compression_then_expansion_proxy",
    ],

    "cross_asset_confirmation": [
        "vix_ret_5",
        "vix_close_to_ma20",
        "uup_ret_5",
        "tlt_ret_5",
        "gld_ret_5",
        "uso_ret_5",
        "qqq_ret_5",
        "iwm_ret_5",
        "xlf_ret_5",
        "smh_ret_5",
        "risk_on_confirmation_score",
        "growth_vs_defensive_5",
        "small_vs_bond_5",
        "equity_vs_dollar_5",
        "semis_vs_market_5",
        "financials_vs_market_5",
    ],

    "macro_event_proxy": [
        "is_month_start_3d",
        "is_month_end_3d",
        "is_quarter_end_5d",
        "is_opex_week_proxy",
        "bm_gap_abs_zscore_60",
        "vix_spike_event",
        "benchmark_stress_event",
        "macro_event_proxy_score",
    ],
})

ALL_FEATURES = deduplicate_features(
    [f for group in FEATURE_GROUPS.values() for f in group]
)

# =========================================================
# DATASET SPLIT / PREP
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


def select_best_threshold(scan_df: pd.DataFrame, objective: str = "f1") -> float:
    if objective not in scan_df.columns:
        objective = "f1"
    best_idx = scan_df[objective].idxmax()
    return float(scan_df.loc[best_idx, "threshold"])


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


def get_primary_score(summary_row: Dict[str, float]) -> float:
    if PRIMARY_SELECTION_METRIC == "valid_auc":
        return float(summary_row.get("valid_auc_best", -999))
    if PRIMARY_SELECTION_METRIC == "valid_pr_auc":
        return float(summary_row.get("valid_pr_auc_best", -999))
    return float(summary_row.get("valid_f1_best", -999))


# =========================================================
# CORE TRAIN / TEST
# =========================================================

def run_model_once(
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

    # default threshold
    train_default = evaluate_predictions(y_train, train_prob, PREDICTION_THRESHOLD)
    valid_default = evaluate_predictions(y_valid, valid_prob, PREDICTION_THRESHOLD)
    test_default  = evaluate_predictions(y_test, test_prob, PREDICTION_THRESHOLD)

    # best threshold on validation
    valid_scan_df = scan_thresholds(y_valid, valid_prob)
    best_threshold = select_best_threshold(valid_scan_df, objective="f1")

    train_best = evaluate_predictions(y_train, train_prob, best_threshold)
    valid_best = evaluate_predictions(y_valid, valid_prob, best_threshold)
    test_best  = evaluate_predictions(y_test, test_prob, best_threshold)

    train_trade_best = evaluate_forward_trading_stats(train_df, train_prob, best_threshold)
    valid_trade_best = evaluate_forward_trading_stats(valid_df, valid_prob, best_threshold)
    test_trade_best  = evaluate_forward_trading_stats(test_df, test_prob, best_threshold)

    feat_imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    feat_imp.to_csv(os.path.join(exp_dir, "feature_importance.csv"), index=False)
    valid_scan_df.to_csv(os.path.join(exp_dir, "valid_threshold_scan.csv"), index=False)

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
    }

    print(f"[DONE] {exp_name}")
    print(
        f"  valid_f1={summary['valid_f1_best']:.4f}, "
        f"test_f1={summary['test_f1_best']:.4f}, "
        f"valid_auc={summary['valid_auc_best']:.4f}, "
        f"test_auc={summary['test_auc_best']:.4f}"
    )

    return summary


# =========================================================
# FEATURE SCREENING MODES
# =========================================================

def run_single_feature_tests(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_root: str
) -> pd.DataFrame:
    rows = []
    root = os.path.join(output_root, "single_feature_tests")
    ensure_output_dir(root)

    for i, feat in enumerate(ALL_FEATURES, start=1):
        print(f"[Single Feature {i}/{len(ALL_FEATURES)}] {feat}")
        try:
            row = run_model_once(
                exp_name=f"single__{feat}",
                feature_cols=[feat],
                train_df=train_df,
                valid_df=valid_df,
                test_df=test_df,
                output_root=root
            )
            row["test_type"] = "single_feature"
            row["feature_or_group"] = feat
            rows.append(row)
        except Exception as e:
            print(f"[WARN] single feature failed: {feat} -> {e}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["valid_f1_best", "valid_auc_best", "test_f1_best"],
            ascending=False
        ).reset_index(drop=True)
        df.to_csv(os.path.join(output_root, "single_feature_summary.csv"), index=False)
    return df


def run_group_tests(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_root: str
) -> pd.DataFrame:
    rows = []
    root = os.path.join(output_root, "group_tests")
    ensure_output_dir(root)

    for i, (group_name, feats) in enumerate(FEATURE_GROUPS.items(), start=1):
        print(f"[Group Test {i}/{len(FEATURE_GROUPS)}] {group_name}")
        try:
            row = run_model_once(
                exp_name=f"group__{group_name}",
                feature_cols=feats,
                train_df=train_df,
                valid_df=valid_df,
                test_df=test_df,
                output_root=root
            )
            row["test_type"] = "group_only"
            row["feature_or_group"] = group_name
            rows.append(row)
        except Exception as e:
            print(f"[WARN] group test failed: {group_name} -> {e}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["valid_f1_best", "valid_auc_best", "test_f1_best"],
            ascending=False
        ).reset_index(drop=True)
        df.to_csv(os.path.join(output_root, "group_summary.csv"), index=False)
    return df


def run_ablation_tests(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_root: str
) -> pd.DataFrame:
    rows = []
    root = os.path.join(output_root, "ablation_tests")
    ensure_output_dir(root)

    full_features = ALL_FEATURES.copy()

    # baseline full model
    full_row = run_model_once(
        exp_name="ablation__FULL_ALL_GROUPS",
        feature_cols=full_features,
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        output_root=root
    )
    full_score = get_primary_score(full_row)

    full_row["test_type"] = "ablation_full"
    full_row["feature_or_group"] = "FULL_ALL_GROUPS"
    full_row["delta_vs_full_valid_primary"] = 0.0
    rows.append(full_row)

    # leave-one-group-out
    for group_name, group_feats in FEATURE_GROUPS.items():
        ablated = [f for f in full_features if f not in set(group_feats)]
        print(f"[Ablation] drop group = {group_name}")
        try:
            row = run_model_once(
                exp_name=f"ablation__drop__{group_name}",
                feature_cols=ablated,
                train_df=train_df,
                valid_df=valid_df,
                test_df=test_df,
                output_root=root
            )
            row["test_type"] = "ablation_drop_group"
            row["feature_or_group"] = group_name
            row["delta_vs_full_valid_primary"] = get_primary_score(row) - full_score
            rows.append(row)
        except Exception as e:
            print(f"[WARN] ablation failed: {group_name} -> {e}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["delta_vs_full_valid_primary", "valid_f1_best", "valid_auc_best"],
            ascending=[False, False, False]
        ).reset_index(drop=True)
        df.to_csv(os.path.join(output_root, "ablation_summary.csv"), index=False)
    return df


def run_forward_selection(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_root: str
) -> Tuple[pd.DataFrame, List[str]]:
    root = os.path.join(output_root, "forward_selection")
    ensure_output_dir(root)

    remaining_groups = list(FEATURE_GROUPS.keys())
    selected_groups = []
    selected_features = []
    history_rows = []

    current_best_score = -999.0

    for step in range(1, MAX_FORWARD_STEPS + 1):
        print(f"\n[Forward Selection] Step {step}")
        best_candidate = None
        best_candidate_score = -999.0
        best_candidate_row = None

        for group_name in remaining_groups:
            trial_groups = selected_groups + [group_name]
            trial_features = deduplicate_features(
                [f for g in trial_groups for f in FEATURE_GROUPS[g]]
            )

            print(f"  try add group: {group_name} (features={len(trial_features)})")

            try:
                row = run_model_once(
                    exp_name=f"forward_step_{step}__{'__'.join(trial_groups)}",
                    feature_cols=trial_features,
                    train_df=train_df,
                    valid_df=valid_df,
                    test_df=test_df,
                    output_root=root
                )
                score = get_primary_score(row)

                if score > best_candidate_score:
                    best_candidate_score = score
                    best_candidate = group_name
                    best_candidate_row = row
            except Exception as e:
                print(f"[WARN] forward step failed for {group_name}: {e}")

        if best_candidate is None:
            print("[Forward Selection] no valid candidate. stop.")
            break

        improvement = best_candidate_score - current_best_score
        print(
            f"[Forward Selection] best add = {best_candidate}, "
            f"score={best_candidate_score:.4f}, improvement={improvement:.4f}"
        )

        if improvement < MIN_VALID_IMPROVEMENT and step > 1:
            print("[Forward Selection] improvement below threshold. stop.")
            break

        selected_groups.append(best_candidate)
        remaining_groups.remove(best_candidate)
        selected_features = deduplicate_features(
            [f for g in selected_groups for f in FEATURE_GROUPS[g]]
        )
        current_best_score = best_candidate_score

        record = dict(best_candidate_row)
        record["forward_step"] = step
        record["selected_group"] = best_candidate
        record["selected_groups_so_far"] = "|".join(selected_groups)
        record["valid_primary_score"] = current_best_score
        history_rows.append(record)

    history_df = pd.DataFrame(history_rows)
    if not history_df.empty:
        history_df.to_csv(os.path.join(output_root, "forward_selection_summary.csv"), index=False)

    return history_df, selected_features


# =========================================================
# MAIN
# =========================================================

def main():
    ensure_output_dir(OUTPUT_DIR)

    print("=========================================================")
    print("Downloading benchmark...")
    print("=========================================================")
    benchmark_raw = download_symbol(BENCHMARK_SYMBOL, DATA_START, DATA_END)
    benchmark_features = add_basic_indicators(benchmark_raw)

    print("=========================================================")
    print("Downloading cross-asset...")
    print("=========================================================")
    cross_asset_features = build_cross_asset_feature_frame(DATA_START, DATA_END)

    print("=========================================================")
    print("Building full feature dataset...")
    print("=========================================================")
    all_frames = []

    for symbol in INDEX_SYMBOLS:
        print(f"Processing {symbol} ...")
        raw = download_symbol(symbol, DATA_START, DATA_END)
        feat_df = build_features_for_symbol(
            raw_df=raw,
            benchmark_features_df=benchmark_features,
            cross_asset_df=cross_asset_features
        )
        all_frames.append(feat_df)

    full_df = pd.concat(all_frames, axis=0).sort_values(["date", "symbol"]).reset_index(drop=True)

    # keep only candidate breakout rows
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

    # save full candidate dataset
    model_df.to_csv(os.path.join(OUTPUT_DIR, "all_candidate_breakouts.csv"), index=False)

    # save feature map
    save_json(FEATURE_GROUPS, os.path.join(OUTPUT_DIR, "feature_groups.json"))
    save_json({"all_features": ALL_FEATURES}, os.path.join(OUTPUT_DIR, "all_features.json"))

    # -----------------------------------------------------
    # 1) single feature tests
    # -----------------------------------------------------
    single_feature_summary = pd.DataFrame()
    if RUN_SINGLE_FEATURE_TESTS:
        print("\n=========================================================")
        print("Running single feature tests...")
        print("=========================================================")
        single_feature_summary = run_single_feature_tests(
            train_df=train_df,
            valid_df=valid_df,
            test_df=test_df,
            output_root=OUTPUT_DIR
        )

    # -----------------------------------------------------
    # 2) group tests
    # -----------------------------------------------------
    group_summary = pd.DataFrame()
    if RUN_GROUP_TESTS:
        print("\n=========================================================")
        print("Running group tests...")
        print("=========================================================")
        group_summary = run_group_tests(
            train_df=train_df,
            valid_df=valid_df,
            test_df=test_df,
            output_root=OUTPUT_DIR
        )

    # -----------------------------------------------------
    # 3) ablation tests
    # -----------------------------------------------------
    ablation_summary = pd.DataFrame()
    if RUN_ABLATION_TESTS:
        print("\n=========================================================")
        print("Running ablation tests...")
        print("=========================================================")
        ablation_summary = run_ablation_tests(
            train_df=train_df,
            valid_df=valid_df,
            test_df=test_df,
            output_root=OUTPUT_DIR
        )

    # -----------------------------------------------------
    # 4) forward selection
    # -----------------------------------------------------
    forward_summary = pd.DataFrame()
    selected_features = []
    if RUN_FORWARD_SELECTION:
        print("\n=========================================================")
        print("Running forward selection...")
        print("=========================================================")
        forward_summary, selected_features = run_forward_selection(
            train_df=train_df,
            valid_df=valid_df,
            test_df=test_df,
            output_root=OUTPUT_DIR
        )

    # -----------------------------------------------------
    # 5) final selected model from forward selection
    # -----------------------------------------------------
    final_selected_summary = None
    if selected_features:
        print("\n=========================================================")
        print("Running final selected model from forward selection...")
        print("=========================================================")
        final_selected_summary = run_model_once(
            exp_name="FINAL_SELECTED_FORWARD_MODEL",
            feature_cols=selected_features,
            train_df=train_df,
            valid_df=valid_df,
            test_df=test_df,
            output_root=OUTPUT_DIR
        )
        save_json(
            {"selected_features": selected_features},
            os.path.join(OUTPUT_DIR, "final_selected_features.json")
        )

    # -----------------------------------------------------
    # Console summaries
    # -----------------------------------------------------
    print("\n=========================================================")
    print("Top single features")
    print("=========================================================")
    if not single_feature_summary.empty:
        print(single_feature_summary.head(20).to_string(index=False))
    else:
        print("No single feature summary.")

    print("\n=========================================================")
    print("Top groups")
    print("=========================================================")
    if not group_summary.empty:
        print(group_summary.head(20).to_string(index=False))
    else:
        print("No group summary.")

    print("\n=========================================================")
    print("Ablation summary")
    print("=========================================================")
    if not ablation_summary.empty:
        print(ablation_summary.to_string(index=False))
    else:
        print("No ablation summary.")

    print("\n=========================================================")
    print("Forward selection summary")
    print("=========================================================")
    if not forward_summary.empty:
        print(forward_summary.to_string(index=False))
    else:
        print("No forward selection summary.")

    print("\n=========================================================")
    print("Saved outputs")
    print("=========================================================")
    print(OUTPUT_DIR)
    print(os.path.join(OUTPUT_DIR, "single_feature_summary.csv"))
    print(os.path.join(OUTPUT_DIR, "group_summary.csv"))
    print(os.path.join(OUTPUT_DIR, "ablation_summary.csv"))
    print(os.path.join(OUTPUT_DIR, "forward_selection_summary.csv"))

    print("\n=========================================================")
    print("Next step")
    print("=========================================================")
    print("1. Look at top single features.")
    print("2. Look at top groups.")
    print("3. Check which group hurts when dropped.")
    print("4. Trust forward selection more than full stacking.")


if __name__ == "__main__":
    main()