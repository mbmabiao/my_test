import warnings
warnings.filterwarnings("ignore")

import math
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================
SYMBOL = "000300.SS"

START_DATE = "2018-01-01"
END_DATE   = "2025-12-31"

INITIAL_CAPITAL = 100000.0
FEE_RATE = 0.001          # 0.1% per side
SLIPPAGE_RATE = 0.0005    # 0.05% per side

# Strategy parameters
BREAKOUT_LOOKBACK = 20
VOLUME_LOOKBACK = 20
VOLUME_RATIO_THRESHOLD = 1.2

RETEST_WINDOW = 10              # after breakout, look for retest within 10 bars
RETEST_TOLERANCE = 0.01         # price can retest within 1% around breakout level

UPPER_SHADOW_MAX = 0.45         # too much upper shadow => suspicious breakout
LOWER_SHADOW_MIN_RETEST = 0.20  # retest bar with decent lower shadow gets preference

ATR_WINDOW = 14
ATR_STOP_MULT = 2.0
TRAILING_STOP_MULT = 2.5
MAX_HOLD_DAYS = 20

TREND_MA_WINDOW = 50
EXIT_MA_WINDOW = 10

PLOT = True


# =========================================================
# DATA LOADING
# =========================================================
def download_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)

    if df.empty:
        raise ValueError(f"No data downloaded for {symbol}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Keep volume if exists, else create fallback
    if "Volume" not in df.columns:
        df["Volume"] = np.nan

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    return df


# =========================================================
# FEATURE ENGINEERING
# =========================================================
def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - prev_close).abs()
    tr3 = (df["Low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window).mean()
    return atr


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Rolling levels (use prior bars only to avoid look-ahead)
    out["rolling_high"] = out["High"].shift(1).rolling(BREAKOUT_LOOKBACK).max()
    out["rolling_low"] = out["Low"].shift(1).rolling(BREAKOUT_LOOKBACK).min()

    # Trend filters
    out["ma_trend"] = out["Close"].rolling(TREND_MA_WINDOW).mean()
    out["ma_exit"] = out["Close"].rolling(EXIT_MA_WINDOW).mean()

    # ATR
    out["atr"] = compute_atr(out, ATR_WINDOW)

    # Candle anatomy
    candle_range = (out["High"] - out["Low"]).replace(0, np.nan)
    out["body"] = (out["Close"] - out["Open"]).abs()
    out["upper_shadow"] = out["High"] - np.maximum(out["Open"], out["Close"])
    out["lower_shadow"] = np.minimum(out["Open"], out["Close"]) - out["Low"]

    out["upper_shadow_ratio"] = (out["upper_shadow"] / candle_range).fillna(0.0)
    out["lower_shadow_ratio"] = (out["lower_shadow"] / candle_range).fillna(0.0)
    out["body_ratio"] = (out["body"] / candle_range).fillna(0.0)

    # Volume features
    valid_volume = out["Volume"].notna() & (out["Volume"] > 0)
    volume_usable_ratio = valid_volume.mean()

    if volume_usable_ratio >= 0.6:
        out["volume_ma"] = out["Volume"].rolling(VOLUME_LOOKBACK).mean()
        out["vol_ratio"] = out["Volume"] / out["volume_ma"]
        out["use_volume_confirm"] = True
    else:
        out["volume_ma"] = np.nan
        out["vol_ratio"] = np.nan
        out["use_volume_confirm"] = False

    # Basic breakout
    out["is_breakout_close"] = out["Close"] > out["rolling_high"]

    # False breakout style bar:
    # price pierced old high, but failed to close above it
    out["is_false_breakout_bar"] = (
        (out["High"] > out["rolling_high"]) &
        (out["Close"] < out["rolling_high"])
    )

    # Strong breakout conditions
    if bool(out["use_volume_confirm"].iloc[-1]):
        out["valid_breakout"] = (
            out["is_breakout_close"] &
            (out["vol_ratio"] > VOLUME_RATIO_THRESHOLD) &
            (out["upper_shadow_ratio"] < UPPER_SHADOW_MAX) &
            (out["Close"] > out["Open"]) &
            (out["Close"] > out["ma_trend"])
        )
    else:
        # Fallback if volume is poor / unavailable
        out["valid_breakout"] = (
            out["is_breakout_close"] &
            (out["upper_shadow_ratio"] < UPPER_SHADOW_MAX) &
            (out["Close"] > out["Open"]) &
            (out["Close"] > out["ma_trend"])
        )

    # Record latest breakout level
    out["breakout_level"] = np.where(out["valid_breakout"], out["rolling_high"], np.nan)
    out["breakout_level_ffill"] = out["breakout_level"].ffill()

    # How many bars since last valid breakout
    breakout_idx = np.where(out["valid_breakout"], np.arange(len(out)), np.nan)
    breakout_idx = pd.Series(breakout_idx, index=out.index).ffill()
    out["bars_since_breakout"] = np.arange(len(out)) - breakout_idx
    out["bars_since_breakout"] = out["bars_since_breakout"].where(~breakout_idx.isna(), np.nan)

    # Retest logic:
    # - within RETEST_WINDOW bars after breakout
    # - low touches breakout level area
    # - close reclaims breakout level
    # - lower shadow decent or close > open
    out["is_retest"] = (
        out["bars_since_breakout"].between(1, RETEST_WINDOW) &
        (out["Low"] <= out["breakout_level_ffill"] * (1 + RETEST_TOLERANCE)) &
        (out["Close"] >= out["breakout_level_ffill"]) &
        (
            (out["lower_shadow_ratio"] >= LOWER_SHADOW_MIN_RETEST) |
            (out["Close"] > out["Open"])
        ) &
        (out["Close"] > out["ma_trend"])
    )

    # Entry score: breakout or retest, but avoid obvious fake breakout bars
    out["entry_signal_raw"] = (
        (out["valid_breakout"] | out["is_retest"]) &
        (~out["is_false_breakout_bar"])
    )

    return out


# =========================================================
# BACKTEST ENGINE
# =========================================================
def backtest_long_only(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = df.copy()

    # Signals generated on day t, executed on day t+1 open
    data["entry_signal"] = data["entry_signal_raw"]
    data["exit_signal_raw"] = False

    cash = INITIAL_CAPITAL
    shares = 0
    in_position = False

    entry_price = None
    entry_date = None
    entry_atr = None
    stop_price = None
    trailing_stop = None
    holding_days = 0

    equity_curve = []
    trades = []

    for i in range(len(data)):
        row = data.iloc[i]
        dt = data.index[i]

        # Mark-to-market before today's decisions
        position_value = shares * row["Close"]
        total_equity = cash + position_value

        equity_curve.append({
            "Date": dt,
            "Close": row["Close"],
            "Cash": cash,
            "Shares": shares,
            "PositionValue": position_value,
            "Equity": total_equity
        })

        # Need next bar open for execution
        if i >= len(data) - 1:
            continue

        next_open = data["Open"].iloc[i + 1]

        if not in_position:
            if bool(row["entry_signal"]):
                buy_price = next_open * (1 + SLIPPAGE_RATE)
                if buy_price <= 0:
                    continue

                max_shares = int(cash / (buy_price * (1 + FEE_RATE)))
                if max_shares <= 0:
                    continue

                trade_cost = max_shares * buy_price
                fee = trade_cost * FEE_RATE

                cash -= (trade_cost + fee)
                shares = max_shares
                in_position = True

                entry_price = buy_price
                entry_date = data.index[i + 1]
                entry_atr = row["atr"] if pd.notna(row["atr"]) else 0.0
                holding_days = 0

                # initial stop
                if pd.notna(row["atr"]):
                    stop_price = entry_price - ATR_STOP_MULT * row["atr"]
                    trailing_stop = entry_price - TRAILING_STOP_MULT * row["atr"]
                else:
                    stop_price = entry_price * 0.95
                    trailing_stop = entry_price * 0.95

        else:
            holding_days += 1

            # Update trailing stop based on today's close
            if pd.notna(row["atr"]):
                trailing_stop = max(trailing_stop, row["Close"] - TRAILING_STOP_MULT * row["atr"])

            # Exit conditions evaluated on day t, executed on t+1 open
            exit_reason = None

            # 1. hard fake-breakout / weakness
            if bool(row["is_false_breakout_bar"]):
                exit_reason = "False breakout"

            # 2. close below breakout level after retest failure
            elif pd.notna(row["breakout_level_ffill"]) and row["Close"] < row["breakout_level_ffill"] * 0.995:
                exit_reason = "Lost breakout level"

            # 3. stop loss / trailing stop
            elif pd.notna(stop_price) and row["Close"] < stop_price:
                exit_reason = "ATR stop"
            elif pd.notna(trailing_stop) and row["Close"] < trailing_stop:
                exit_reason = "Trailing stop"

            # 4. trend weakening
            elif pd.notna(row["ma_exit"]) and row["Close"] < row["ma_exit"]:
                exit_reason = "Below exit MA"

            # 5. time stop
            elif holding_days >= MAX_HOLD_DAYS:
                exit_reason = "Time stop"

            if exit_reason is not None:
                sell_price = next_open * (1 - SLIPPAGE_RATE)
                proceeds = shares * sell_price
                fee = proceeds * FEE_RATE
                cash += (proceeds - fee)

                pnl = (sell_price - entry_price) * shares
                total_cost_in = entry_price * shares * FEE_RATE
                total_cost_out = sell_price * shares * FEE_RATE
                net_pnl = pnl - total_cost_in - total_cost_out

                ret = (sell_price / entry_price) - 1.0

                trades.append({
                    "EntryDate": entry_date,
                    "ExitDate": data.index[i + 1],
                    "EntryPrice": entry_price,
                    "ExitPrice": sell_price,
                    "Shares": shares,
                    "GrossPnL": pnl,
                    "NetPnL": net_pnl,
                    "Return": ret,
                    "HoldingDays": holding_days,
                    "ExitReason": exit_reason
                })

                shares = 0
                in_position = False
                entry_price = None
                entry_date = None
                entry_atr = None
                stop_price = None
                trailing_stop = None
                holding_days = 0

    equity_df = pd.DataFrame(equity_curve).set_index("Date")
    trades_df = pd.DataFrame(trades)

    return equity_df, trades_df


# =========================================================
# METRICS
# =========================================================
def compute_metrics(equity_df: pd.DataFrame, price_df: pd.DataFrame, trades_df: pd.DataFrame) -> dict:
    equity = equity_df["Equity"].copy()
    daily_ret = equity.pct_change().fillna(0.0)

    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    annualized_return = (1.0 + total_return) ** (252 / max(len(equity), 1)) - 1.0 if len(equity) > 1 else np.nan
    annualized_vol = daily_ret.std() * np.sqrt(252)

    sharpe = np.nan
    if annualized_vol > 1e-12:
        sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252)

    cummax = equity.cummax()
    drawdown = equity / cummax - 1.0
    max_drawdown = drawdown.min()

    # Benchmark: buy and hold
    benchmark = price_df["Close"] / price_df["Close"].iloc[0]
    benchmark_return = benchmark.iloc[-1] - 1.0

    num_trades = len(trades_df)
    win_rate = trades_df["NetPnL"].gt(0).mean() if num_trades > 0 else np.nan
    avg_trade_return = trades_df["Return"].mean() if num_trades > 0 else np.nan
    profit_factor = np.nan
    if num_trades > 0:
        gross_profit = trades_df.loc[trades_df["NetPnL"] > 0, "NetPnL"].sum()
        gross_loss = -trades_df.loc[trades_df["NetPnL"] < 0, "NetPnL"].sum()
        if gross_loss > 1e-12:
            profit_factor = gross_profit / gross_loss

    return {
        "Start Equity": equity.iloc[0],
        "End Equity": equity.iloc[-1],
        "Total Return": total_return,
        "Annualized Return": annualized_return,
        "Annualized Vol": annualized_vol,
        "Sharpe": sharpe,
        "Max Drawdown": max_drawdown,
        "Benchmark Return": benchmark_return,
        "Number of Trades": num_trades,
        "Win Rate": win_rate,
        "Average Trade Return": avg_trade_return,
        "Profit Factor": profit_factor
    }


def print_metrics(metrics: dict):
    print("\n" + "=" * 60)
    print("BACKTEST SUMMARY")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, (float, np.floating)):
            if "Return" in k or "Drawdown" in k or "Rate" in k:
                print(f"{k:20s}: {v:>10.2%}")
            else:
                print(f"{k:20s}: {v:>10.4f}")
        else:
            print(f"{k:20s}: {v}")


# =========================================================
# PLOTTING
# =========================================================
def plot_results(price_df: pd.DataFrame, equity_df: pd.DataFrame, trades_df: pd.DataFrame):
    benchmark_equity = INITIAL_CAPITAL * (price_df["Close"] / price_df["Close"].iloc[0])

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Top: price + trades
    axes[0].plot(price_df.index, price_df["Close"], label="000300.SS Close", linewidth=1.2)
    axes[0].plot(price_df.index, price_df["ma_trend"], label=f"MA{TREND_MA_WINDOW}", linewidth=1.0, alpha=0.8)

    if len(trades_df) > 0:
        entry_dates = pd.to_datetime(trades_df["EntryDate"])
        exit_dates = pd.to_datetime(trades_df["ExitDate"])

        entry_prices = []
        exit_prices = []

        for dt in entry_dates:
            if dt in price_df.index:
                entry_prices.append(price_df.loc[dt, "Open"])
            else:
                entry_prices.append(np.nan)

        for dt in exit_dates:
            if dt in price_df.index:
                exit_prices.append(price_df.loc[dt, "Open"])
            else:
                exit_prices.append(np.nan)

        axes[0].scatter(entry_dates, entry_prices, marker="^", s=60, label="Entry")
        axes[0].scatter(exit_dates, exit_prices, marker="v", s=60, label="Exit")

    axes[0].set_title("Price and Trade Marks")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bottom: equity
    axes[1].plot(equity_df.index, equity_df["Equity"], label="Strategy Equity", linewidth=1.5)
    axes[1].plot(benchmark_equity.index, benchmark_equity, label="Buy & Hold Equity", linewidth=1.2, alpha=0.85)
    axes[1].set_title("Equity Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    df = download_data(SYMBOL, START_DATE, END_DATE)
    df = add_features(df)

    equity_df, trades_df = backtest_long_only(df)
    metrics = compute_metrics(equity_df, df, trades_df)

    print_metrics(metrics)

    print("\nRecent trades:")
    if len(trades_df) > 0:
        print(trades_df.tail(10).to_string(index=False))
    else:
        print("No trades generated.")

    if PLOT:
        plot_results(df, equity_df, trades_df)