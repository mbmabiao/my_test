import numpy as np
import pandas as pd

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """
    经典ATR: TR = max(H-L, |H-PrevC|, |L-PrevC|), ATR = EMA(TR, n)
    """
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    return ema(pd.Series(tr, index=df.index), n)


def rolling_mad(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    """
    Rolling Median Absolute Deviation with min_periods.
    """
    med = s.rolling(window=window, min_periods=min_periods).median()
    mad = (s - med).abs().rolling(window=window, min_periods=min_periods).median()
    return mad

def robust_zscore(
    s: pd.Series,
    window: int = 756,
    min_periods: int = 120,
    eps: float = 1e-8
) -> pd.Series:
    """
    鲁棒Z: (x - rolling_median) / (1.4826 * MAD)
    - 支持 min_periods，早期样本也能出数
    - 当 MAD≈0 或数值异常时，自动回退到滚动标准Z分
    """
    roll = s.rolling(window=window, min_periods=min_periods)
    med = roll.median()
    mad = rolling_mad(s, window=window, min_periods=min_periods)
    denom = 1.4826 * mad

    # Robust Z
    z_robust = (s - med) / denom.replace(0, np.nan)

    # Fallback: rolling standard Z
    mean = roll.mean()
    std = roll.std(ddof=0)
    z_std = (s - mean) / std.replace(0, np.nan)

    use_fallback = (denom.abs() < eps) | (~np.isfinite(z_robust))
    z = z_robust.where(~use_fallback, z_std)
    return z

def winsorize(s: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    lo = s.quantile(lower_q)
    hi = s.quantile(upper_q)
    return s.clip(lower=lo, upper=hi)

def rolling_quantile(s: pd.Series, window: int, q: float, min_periods: int | None = None) -> pd.Series:
    """
    滚动分位数；min_periods 不传则默认取 max(20, int(window*0.3))
    """
    if min_periods is None:
        min_periods = max(20, int(window * 0.3))
    return s.rolling(window=window, min_periods=min_periods).quantile(q)


def pct_return(series: pd.Series, window: int) -> pd.Series:
    return series.pct_change(periods=window)

def log_return(series: pd.Series, window: int) -> pd.Series:
    return np.log(series).diff(window)

def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)
