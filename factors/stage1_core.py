import numpy as np
import pandas as pd
from .utils import ema, robust_zscore, rolling_quantile, safe_div

# 可按需调小窗口或升min_periods
Z_WINDOW = 756
Z_MINP   = 120

def compute_stage1_core(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    high  = out["High"]
    low   = out["Low"]
    vol   = out["Volume"]

    # === 1) 动量与趋势 ===
    out["mom_20"] = np.log(close).diff(20)
    out["mom_63"] = np.log(close).diff(63)

    ma20  = close.rolling(20, min_periods=20).mean()
    ma63  = close.rolling(63, min_periods=30).mean()
    ma200 = close.rolling(200, min_periods=60).mean()

    out["ma_gap_20"] = safe_div(close, ma20) - 1.0
    out["ma_gap_63"] = safe_div(close, ma63) - 1.0

    # Donchian 20日突破（先留为0/1，再做平滑）
    hh20 = high.rolling(20, min_periods=20).max()
    out["break_high_20_raw"] = (close >= hh20).astype(int)
    # 先做滚动均值平滑（避免MAD=0）
    out["break_high_20"] = out["break_high_20_raw"].rolling(60, min_periods=20).mean()

    # MACD
    ema12 = ema(close, 12)
    ema26 = ema(close, 26)
    macd_line   = ema12 - ema26
    macd_signal = ema(macd_line, 9)
    out["macd_hist"] = macd_line - macd_signal

    # 趋势状态
    out["regime_trend"] = (close > ma200).astype(int)

    # === 2) 波动/区间：Vol Squeeze ===
    rolling_std20 = close.rolling(20, min_periods=20).std()
    upper = ma20 + 2 * rolling_std20
    lower = ma20 - 2 * rolling_std20
    bb_width = (upper - lower) / ma20
    out["bb_width"] = bb_width

    # 低带宽缺口（先做滚动分位，再与bb_width比较）
    q20 = rolling_quantile(bb_width, window=120, q=0.20, min_periods=60)
    squeeze_raw = (q20 - bb_width).clip(lower=0)
    # 平滑，避免一堆0导致MAD=0
    out["vol_squeeze"] = squeeze_raw.rolling(20, min_periods=10).mean()

    # === 3) 标准化（鲁棒z，带回退） ===
    def zcol(s: pd.Series) -> pd.Series:
        return robust_zscore(s.astype(float), window=Z_WINDOW, min_periods=Z_MINP)

    z_mom20   = zcol(out["mom_20"]).rename("z_mom20")
    z_mom63   = zcol(out["mom_63"]).rename("z_mom63")
    z_gap20   = zcol(out["ma_gap_20"]).rename("z_gap20")
    z_break20 = zcol(out["break_high_20"]).rename("z_break20")
    z_macd    = zcol(out["macd_hist"]).rename("z_macd")
    z_squeeze = zcol(out["vol_squeeze"]).rename("z_squeeze")

    group_A = pd.concat([z_mom20, z_mom63, z_gap20, z_break20, z_macd], axis=1).mean(axis=1)
    group_C = z_squeeze

    regime = out["regime_trend"].fillna(0)
    tech_raw = regime * (0.70 * group_A + 0.30 * group_C) \
             + (1 - regime) * (0.50 * group_A + 0.50 * group_C)

    out["TechScore_core"] = robust_zscore(tech_raw, window=Z_WINDOW, min_periods=Z_MINP)

    keep_cols = [
        "mom_20","mom_63","ma_gap_20","break_high_20","macd_hist",
        "vol_squeeze","bb_width","regime_trend","TechScore_core"
    ]
    return out[keep_cols]
