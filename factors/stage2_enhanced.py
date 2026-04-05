import numpy as np
import pandas as pd
from .utils import robust_zscore

Z_WINDOW = 756
Z_MINP   = 120

def _rsi(series: pd.Series, n: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    roll_up = up.ewm(alpha=1/n, adjust=False).mean()
    roll_down = down.ewm(alpha=1/n, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_stage2_enhanced(df_price: pd.DataFrame, df_stage1: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df_price.index)
    close = df_price["Close"]
    vol   = df_price["Volume"].astype(float)

    # 6) RSI → 仅取超卖得分
    rsi14 = _rsi(close, 14)
    mr_rsi = ((30 - rsi14) / 30).clip(lower=0.0)
    out["rsi_14"] = rsi14
    out["mr_rsi"] = mr_rsi

    # 7) 布林下轨偏离
    ma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std()
    lower = ma20 - 2 * std20
    mr_bb = ((lower - close) / close).clip(lower=0.0).rolling(10, min_periods=5).mean()
    out["mr_bb"] = mr_bb

    # 8) 放量确认（仅配合正动量）
    mom5 = np.log(close).diff(5)
    vol_q70 = vol.rolling(252, min_periods=60).quantile(0.70)
    vol_confirm = ((vol - vol_q70) / vol_q70.replace(0, np.nan)).clip(lower=0.0)
    vol_confirm = vol_confirm * (mom5 > 0).astype(float)
    out["vol_confirm"] = vol_confirm

    # 标准化
    z_mr_rsi = robust_zscore(out["mr_rsi"], window=Z_WINDOW, min_periods=Z_MINP)
    z_mr_bb  = robust_zscore(out["mr_bb"],  window=Z_WINDOW, min_periods=Z_MINP)
    z_vconf  = robust_zscore(out["vol_confirm"], window=Z_WINDOW, min_periods=Z_MINP)

    group_B = pd.concat([z_mr_rsi, z_mr_bb], axis=1).mean(axis=1)
    group_D = z_vconf

    regime_trend = df_stage1["regime_trend"].reindex(out.index).fillna(0)
    tech_core = df_stage1["TechScore_core"].reindex(out.index)

    s2_raw = regime_trend * (0.20 * group_B + 0.10 * group_D) \
           + (1 - regime_trend) * (0.45 * group_B + 0.15 * group_D)

    tech_stage2_raw = 0.8 * tech_core + 0.2 * s2_raw
    out["TechScore_stage2"] = robust_zscore(tech_stage2_raw, window=Z_WINDOW, min_periods=Z_MINP)

    return out[["rsi_14", "mr_rsi", "mr_bb", "vol_confirm", "TechScore_stage2"]]
