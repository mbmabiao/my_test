import warnings
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# =========================================================
# CONFIG
# =========================================================
SYMBOL = "000300.SS"

# Full sample download window
DATA_START = "2018-01-01"
DATA_END   = "2025-12-31"

# Rolling input window length
INPUT_DAYS = 20

# Label threshold for T+1 return
UP_THRESHOLD = 0.003     # +0.3%
DOWN_THRESHOLD = -0.003  # -0.3%

# Time split
TRAIN_START = "2019-01-01"
TRAIN_END   = "2022-12-31"

VALID_START = "2023-01-01"
VALID_END   = "2023-12-31"

TEST_START  = "2024-01-01"
TEST_END    = "2025-12-31"

# Model params
RANDOM_STATE = 42
N_ESTIMATORS = 500
MAX_DEPTH = 6
LEARNING_RATE = 0.03
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
MIN_CHILD_WEIGHT = 5
REG_ALPHA = 0.0
REG_LAMBDA = 1.0
EARLY_STOPPING_ROUNDS = 50

# Breakout confirmation params
BREAKOUT_BUFFER = 0.005      # 0.5%
BREAKOUT_VOL_MULT = 1.2      # volume > 1.2 * vol_ma10


# =========================================================
# DATA LOADING
# =========================================================
def load_ohlcv(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)

    if df.empty:
        raise ValueError(f"No data downloaded for {symbol}")

    df.index = pd.to_datetime(df.index)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required_cols].copy()
    df = df.dropna()
    return df


# =========================================================
# FEATURE ENGINEERING
# =========================================================
def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    eps = 1e-6

    # Basic returns relative to previous close
    out["prev_close"] = out["Close"].shift(1)

    out["open_ret"]  = out["Open"]  / out["prev_close"] - 1.0
    out["high_ret"]  = out["High"]  / out["prev_close"] - 1.0
    out["low_ret"]   = out["Low"]   / out["prev_close"] - 1.0
    out["close_ret"] = out["Close"] / out["prev_close"] - 1.0

    # Candle body
    out["body_signed"] = out["close_ret"] - out["open_ret"]
    out["body_abs"] = out["body_signed"].abs()

    # Upper / lower shadow
    out["upper_shadow"] = out["high_ret"] - np.maximum(out["close_ret"], out["open_ret"])
    out["lower_shadow"] = np.minimum(out["open_ret"], out["close_ret"]) - out["low_ret"]

    # Daily range
    out["daily_range"] = out["high_ret"] - out["low_ret"]

    # Shape ratios
    out["body_to_range"] = out["body_abs"] / (out["daily_range"] + eps)
    out["upper_to_range"] = out["upper_shadow"] / (out["daily_range"] + eps)
    out["lower_to_range"] = out["lower_shadow"] / (out["daily_range"] + eps)

    # Volume relative to body size
    out["vol_body_ratio"] = out["Volume"] / (out["body_abs"] + 0.0005)
    out["log_vol_body_ratio"] = np.log1p(out["vol_body_ratio"])

    # Volume relative to MA10
    out["vol_ma10"] = out["Volume"].rolling(10).mean()
    out["vol_rel_ma10"] = out["Volume"] / (out["vol_ma10"] + eps)

    # Momentum
    out["mom_20"] = out["Close"] / out["Close"].shift(20) - 1.0
    out["mom_40"] = out["Close"] / out["Close"].shift(40) - 1.0
    out["mom_60"] = out["Close"] / out["Close"].shift(60) - 1.0

    # Extra baseline features
    out["ret_1d"] = out["Close"].pct_change(1)
    out["ret_5d"] = out["Close"].pct_change(5)
    out["volatility_10"] = out["ret_1d"].rolling(10).std()
    out["volatility_20"] = out["ret_1d"].rolling(20).std()

    # 20-day high / low support-resistance features (excluding today)
    out["rolling_high_20"] = out["High"].shift(1).rolling(20).max()
    out["rolling_low_20"] = out["Low"].shift(1).rolling(20).min()

    out["dist_to_high_20"] = out["Close"] / out["rolling_high_20"] - 1.0
    out["dist_to_low_20"] = out["Close"] / out["rolling_low_20"] - 1.0

    # Close breakout above prior 20-day high
    out["is_breakout_close_20"] = (out["Close"] > out["rolling_high_20"]).astype(int)

    # Breakout strength
    out["breakout_strength_20"] = out["Close"] / out["rolling_high_20"] - 1.0

    # Volume-confirmed valid breakout
    out["is_breakout_confirmed_20"] = (
        (out["Close"] > out["rolling_high_20"] * (1 + BREAKOUT_BUFFER)) &
        (out["Volume"] > out["vol_ma10"] * BREAKOUT_VOL_MULT)
    ).astype(int)

    # Target: next-day return
    out["t1_return"] = out["Close"].shift(-1) / out["Close"] - 1.0

    def map_label(x):
        if pd.isna(x):
            return np.nan
        if x >= UP_THRESHOLD:
            return 2   # up
        elif x <= DOWN_THRESHOLD:
            return 0   # down
        else:
            return 1   # flat

    out["target"] = out["t1_return"].apply(map_label)

    return out


def build_supervised_dataset(df: pd.DataFrame, input_days: int):
    feature_cols = [
        "body_signed",
        "body_abs",
        "upper_shadow",
        "lower_shadow",
        "body_to_range",
        "upper_to_range",
        "lower_to_range",
        "log_vol_body_ratio",
        "vol_rel_ma10",
        "mom_20",
        "mom_40",
        "mom_60",
        "ret_1d",
        "ret_5d",
        "volatility_10",
        "volatility_20",
        "dist_to_high_20",
        "dist_to_low_20",
        "is_breakout_close_20",
        "is_breakout_confirmed_20",
        "breakout_strength_20",
    ]

    rows = []
    targets = []
    dates = []

    for i in range(input_days - 1, len(df)):
        current_date = df.index[i]

        # features from [i-input_days+1 ... i]
        window = df.iloc[i - input_days + 1:i + 1]

        # target attached to day i => T+1 return from day i close
        y = df.iloc[i]["target"]

        if pd.isna(y):
            continue

        feats = {}
        bad = False

        for lag_idx, (_, row) in enumerate(window.iterrows()):
            for col in feature_cols:
                val = row[col]
                if pd.isna(val) or np.isinf(val):
                    bad = True
                    break
                feats[f"{col}_t-{input_days - 1 - lag_idx}"] = float(val)
            if bad:
                break

        if bad:
            continue

        rows.append(feats)
        targets.append(int(y))
        dates.append(current_date)

    X = pd.DataFrame(rows, index=pd.to_datetime(dates))
    y = pd.Series(targets, index=X.index, name="target")

    return X, y


# =========================================================
# SPLIT
# =========================================================
def date_slice(X: pd.DataFrame, y: pd.Series, start: str, end: str):
    mask = (X.index >= pd.to_datetime(start)) & (X.index <= pd.to_datetime(end))
    return X.loc[mask].copy(), y.loc[mask].copy()


# =========================================================
# EVAL
# =========================================================
LABEL_MAP = {0: "down", 1: "flat", 2: "up"}
LABEL_ORDER = [0, 1, 2]


def evaluate_split(name: str, y_true: pd.Series, y_pred: np.ndarray):
    acc = accuracy_score(y_true, y_pred)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print(f"\n{'=' * 70}")
    print(f"{name} RESULTS")
    print(f"{'=' * 70}")
    print(f"Accuracy            : {acc:.4f}")
    print(f"Precision (macro)   : {precision_macro:.4f}")
    print(f"Recall (macro)      : {recall_macro:.4f}")
    print(f"F1 (macro)          : {f1_macro:.4f}")
    print(f"Precision (weighted): {precision_weighted:.4f}")
    print(f"Recall (weighted)   : {recall_weighted:.4f}")
    print(f"F1 (weighted)       : {f1_weighted:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        target_names=[LABEL_MAP[i] for i in LABEL_ORDER],
        digits=4,
        zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{LABEL_MAP[i]}" for i in LABEL_ORDER],
        columns=[f"pred_{LABEL_MAP[i]}" for i in LABEL_ORDER]
    )
    print("Confusion Matrix:")
    print(cm_df)


# =========================================================
# PLOT
# =========================================================
def plot_candlestick_with_predictions(
    raw_df: pd.DataFrame,
    pred_table: pd.DataFrame,
    title: str = "Test Candlestick with Predictions",
    save_path: str = "test_predictions_candlestick.png",
    max_bars: int = 250
):
    """
    Plot candlestick chart for the test period and overlay model predictions.

    raw_df: original OHLCV dataframe indexed by date
    pred_table: dataframe indexed by date, must contain:
        - y_true
        - y_pred
        - y_true_label
        - y_pred_label
    """

    if pred_table.empty:
        print("No prediction data to plot.")
        return

    # Keep only dates available in both tables
    plot_df = raw_df.loc[raw_df.index.intersection(pred_table.index)].copy()
    plot_df = plot_df.join(pred_table[["y_true", "y_pred", "y_true_label", "y_pred_label"]], how="left")

    if plot_df.empty:
        print("No overlapping dates between raw_df and pred_table.")
        return

    # Only plot the most recent max_bars bars to avoid overcrowding
    if len(plot_df) > max_bars:
        plot_df = plot_df.iloc[-max_bars:].copy()

    fig, ax = plt.subplots(figsize=(16, 8))

    dates = mdates.date2num(plot_df.index.to_pydatetime())
    width = 0.6  # candle body width in days

    # Draw candlesticks manually
    # A-share style requested:
    # up candle   -> red
    # down candle -> green
    for x, (_, row) in zip(dates, plot_df.iterrows()):
        o = row["Open"]
        h = row["High"]
        l = row["Low"]
        c = row["Close"]

        color = "red" if c >= o else "green"

        # Wick
        ax.plot([x, x], [l, h], color=color, linewidth=1)

        # Body
        body_low = min(o, c)
        body_height = max(abs(c - o), 1e-6)
        rect = Rectangle(
            (x - width / 2, body_low),
            width,
            body_height,
            facecolor=color,
            edgecolor=color,
            alpha=0.85
        )
        ax.add_patch(rect)

    # Prediction markers
    price_range = plot_df["High"].max() - plot_df["Low"].min()
    if price_range <= 0:
        price_range = 1.0

    up_offset = price_range * 0.015
    down_offset = price_range * 0.015

    pred_up = plot_df[plot_df["y_pred"] == 2]
    pred_down = plot_df[plot_df["y_pred"] == 0]
    pred_flat = plot_df[plot_df["y_pred"] == 1]

    # Predicted up -> red triangle below low
    if not pred_up.empty:
        ax.scatter(
            mdates.date2num(pred_up.index.to_pydatetime()),
            pred_up["Low"] - down_offset,
            marker="^",
            color="red",
            s=80,
            label="Pred Up"
        )

    # Predicted down -> green triangle above high
    if not pred_down.empty:
        ax.scatter(
            mdates.date2num(pred_down.index.to_pydatetime()),
            pred_down["High"] + up_offset,
            marker="v",
            color="green",
            s=80,
            label="Pred Down"
        )

    # Flat prediction -> blue circle at close
    if not pred_flat.empty:
        ax.scatter(
            mdates.date2num(pred_flat.index.to_pydatetime()),
            pred_flat["Close"],
            marker="o",
            color="blue",
            s=30,
            alpha=0.7,
            label="Pred Flat"
        )

    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Price")
    ax.grid(True, linestyle="--", alpha=0.3)

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)

    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"Saved candlestick prediction chart to: {save_path}")


def main():
    print("=" * 70)
    print("NEXT-DAY RETURN 3-CLASS CLASSIFICATION TEST (XGBOOST)")
    print("=" * 70)
    print(f"Symbol         : {SYMBOL}")
    print(f"Data window    : {DATA_START} ~ {DATA_END}")
    print(f"Input days     : {INPUT_DAYS}")
    print(f"Train          : {TRAIN_START} ~ {TRAIN_END}")
    print(f"Validate       : {VALID_START} ~ {VALID_END}")
    print(f"Test           : {TEST_START} ~ {TEST_END}")
    print(f"Thresholds     : up >= {UP_THRESHOLD:.2%}, down <= {DOWN_THRESHOLD:.2%}")
    print(f"Breakout buffer: {BREAKOUT_BUFFER:.2%}")
    print(f"Vol confirm    : volume > {BREAKOUT_VOL_MULT:.2f} * vol_ma10")

    df = load_ohlcv(SYMBOL, DATA_START, DATA_END)
    df = add_base_features(df)
    X, y = build_supervised_dataset(df, INPUT_DAYS)

    X_train, y_train = date_slice(X, y, TRAIN_START, TRAIN_END)
    X_valid, y_valid = date_slice(X, y, VALID_START, VALID_END)
    X_test, y_test = date_slice(X, y, TEST_START, TEST_END)

    print("\nSample counts:")
    print(f"  Train samples : {len(X_train)}")
    print(f"  Valid samples : {len(X_valid)}")
    print(f"  Test samples  : {len(X_test)}")

    if len(X_train) == 0 or len(X_valid) == 0 or len(X_test) == 0:
        raise ValueError("One of train/valid/test splits is empty. Please adjust dates.")

    print("\nClass distribution:")
    for split_name, y_split in [("Train", y_train), ("Valid", y_valid), ("Test", y_test)]:
        vc = y_split.value_counts().sort_index()
        dist = {LABEL_MAP[k]: int(vc.get(k, 0)) for k in LABEL_ORDER}
        print(f"  {split_name}: {dist}")

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        min_child_weight=MIN_CHILD_WEIGHT,
        reg_alpha=REG_ALPHA,
        reg_lambda=REG_LAMBDA,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="mlogloss",
        tree_method="hist"
    )

    print("\nTraining model...")
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_valid, y_valid)],
        verbose=False
    )

    # 如果你的 xgboost 版本支持，也可以改成：
    # model.fit(
    #     X_train,
    #     y_train,
    #     eval_set=[(X_train, y_train), (X_valid, y_valid)],
    #     verbose=False,
    #     early_stopping_rounds=EARLY_STOPPING_ROUNDS
    # )

    train_pred = model.predict(X_train)
    valid_pred = model.predict(X_valid)
    test_pred = model.predict(X_test)

    evaluate_split("TRAIN", y_train, train_pred)
    evaluate_split("VALID", y_valid, valid_pred)
    evaluate_split("TEST", y_test, test_pred)

    fi = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)

    print("\nTop 30 Feature Importances:")
    print(fi.head(30).to_string())

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        pred_table = pd.DataFrame(index=X_test.index)
        pred_table["y_true"] = y_test
        pred_table["y_pred"] = test_pred
        pred_table["prob_down"] = proba[:, 0]
        pred_table["prob_flat"] = proba[:, 1]
        pred_table["prob_up"] = proba[:, 2]
        pred_table["y_true_label"] = pred_table["y_true"].map(LABEL_MAP)
        pred_table["y_pred_label"] = pred_table["y_pred"].map(LABEL_MAP)

        print("\nTest prediction preview:")
        print(pred_table.head(10).to_string())

        plot_candlestick_with_predictions(
            raw_df=df,
            pred_table=pred_table,
            title=f"{SYMBOL} Test Candlestick with XGBoost Predictions",
            save_path=f"{SYMBOL.replace('.', '_')}_xgboost_test_predictions_candlestick.png",
            max_bars=200
        )

    print("\nDone.")


if __name__ == "__main__":
    main()