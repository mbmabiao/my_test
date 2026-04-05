import pandas as pd
import numpy as np
import yfinance as yf

def load_ohlcv(
    ticker: str,
    start: str = "2020-01-01",
    end: str | None = None,
    interval: str = "1d",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    统一数据入口（独立于 bt_runner）：
    - 默认 auto_adjust=True：返回前复权/含分红的 OHLC
    - 不做兜底填充，缺什么就是缺
    - 强制使用 'Close' 列作为唯一价格口径
    """
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise ValueError(f"[load_ohlcv] Empty dataframe for {ticker}")

    # MultiIndex -> single level
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[load_ohlcv] Missing columns for {ticker}: {missing}")

    return df


def select_close_series(df: pd.DataFrame, ticker: str = "") -> pd.Series:
    """
    严格使用 'Adj Close' 列作为收盘价序列。
    若不存在，则直接报错，不做任何兜底。
    """
    if "Adj Close" in df.columns:
        return pd.to_numeric(df["Adj Close"], errors="coerce")

    raise ValueError(
        f"'Adj Close' column not found in dataframe{f' for {ticker}' if ticker else ''}. "
        "Ensure your data loader (e.g., yfinance with auto_adjust=False) provides 'Adj Close'."