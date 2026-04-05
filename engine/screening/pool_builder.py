# engine/screening/build_pairs_pool.py
import os
import sys
import argparse
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import coint, adfuller


# =========================
# 数据加载（只认 Adj Close）
# =========================
def load_ohlcv(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    统一数据入口：
    - 固定 auto_adjust=False：确保返回含 'Adj Close' 的原始OHLCV
    - 不做兜底填充；缺列/为空则抛异常，由上层决定是否跳过
    """
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,      # 'Adj Close'
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise ValueError(f"[load_ohlcv] Empty dataframe for {ticker}")

    # MultiIndex -> 单层
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # tz-naive
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    # 关键：用复权 Close 生成 'Adj Close'
    if "Close" not in df.columns:
        raise ValueError(f"[load_ohlcv] 'Close' missing for {ticker} (auto_adjust=True)")
    df = df.copy()
    df["Adj Close"] = pd.to_numeric(df["Close"], errors="coerce")
    if df["Adj Close"].isna().all():
        raise ValueError(f"[load_ohlcv] 'Adj Close' all NaN for {ticker} (derived from Close)")

    return df

def select_adj_close(df: pd.DataFrame, *, ticker: str = "") -> pd.Series:
    """严格使用 'Adj Close'。不存在就抛异常（由上层决定是否跳过该标的/配对）"""
    if "Adj Close" not in df.columns:
        raise ValueError(f"'Adj Close' not found{f' for {ticker}' if ticker else ''}")
    s = pd.to_numeric(df["Adj Close"], errors="coerce")
    if s.notna().sum() == 0:
        raise ValueError(f"'Adj Close' all NaN{f' for {ticker}' if ticker else ''}")
    return s


# =========================
# 组合生成（仅支持 2 元配对）
# =========================
def _normalize_ticker_value(t) -> str:
    # 防止 YAML 1.1 把 ON/OFF 解析成布尔
    if isinstance(t, bool):
        mapped = "ON" if t else "OFF"
        print(f"[WARN] Ticker parsed as bool {t}; interpreted as '{mapped}'. Quote it in YAML.")
        return mapped
    return str(t).strip()


def make_pairs(cfg_universe: Dict[str, Any]) -> List[List[str]]:
    """
    只做 2 元组配对：
    - 若提供 universe.groups：仅在每个启用组内做两两配对（不跨组）。
    - 否则回退到 universe.tickers：全体两两配对。
    """
    from itertools import combinations

    groups = cfg_universe.get("groups")
    if groups:
        # 支持 dict 或 list 两种写法
        iterable = groups.items() if isinstance(groups, dict) else [(str(i), g) for i, g in enumerate(groups)]
        pairs: List[List[str]] = []

        for _name, g in iterable:
            if not isinstance(g, dict) or not g.get("enabled", True):
                continue
            raw_tickers = list(g.get("tickers") or [])
            tickers = [_normalize_ticker_value(t) for t in raw_tickers]
            tickers = sorted(set([t for t in tickers if t]))  # 去重 + 稳定

            if len(tickers) < 2:
                continue

            # 只在组内两两配对
            pairs.extend([list(c) for c in combinations(tickers, 2)])

        # 组间不交叉；但不同组里可能出现相同 pair，去重一下
        seen = set()
        uniq = []
        for a, b in pairs:
            key = (a, b) if a <= b else (b, a)
            if key not in seen:
                seen.add(key)
                uniq.append([key[0], key[1]])
        if not uniq:
            raise ValueError("[config] universe.groups 未产生任何有效配对（检查 enabled/tickers 是否为空）")
        return uniq

    # 没有 groups 就回退到 tickers：全体两两配对
    raw_tickers = list((cfg_universe.get("tickers") or []))
    tickers = sorted(set(_normalize_ticker_value(t) for t in raw_tickers))
    if len(tickers) < 2:
        raise ValueError("[config] 请提供至少 2 只股票：universe.groups 或 universe.tickers")
    return [list(c) for c in combinations(tickers, 2)]


# =========================
# 评估（只用 Adj Close）
# =========================
def _align_adj_close(df_y: pd.DataFrame, df_x: pd.DataFrame, *, y_ticker: str, x_ticker: str) -> Tuple[pd.Series, pd.Series]:
    sy = select_adj_close(df_y, ticker=y_ticker)
    sx = select_adj_close(df_x, ticker=x_ticker)
    joined = pd.concat([sy.rename("y"), sx.rename("x")], axis=1).dropna()
    return joined["y"], joined["x"]


def _ols_y_on_x(y: pd.Series, x: pd.Series) -> Tuple[float, float, float]:
    X = add_constant(x.values)
    model = OLS(y.values, X, hasconst=True)
    res = model.fit()
    return float(res.params[0]), float(res.params[1]), float(res.rsquared_adj)


def _eg_adf_pvalues(y: pd.Series, x: pd.Series, *, use_log: bool) -> Tuple[float, float]:
    """
    返回 (p_eg, p_adf)。任一失败则返回 np.nan
    - EG: coint(y, x)
    - ADF: 对 OLS 残差做 ADF
    """
    # 可选 log（剔除非正值）
    if use_log:
        mask = (y.values > 0) & (x.values > 0)
        y = y[mask]
        x = x[mask]
        if len(y) < 10:
            return np.nan, np.nan
        y = pd.Series(np.log(y.values), index=y.index)
        x = pd.Series(np.log(x.values), index=x.index)

    # EG
    try:
        _, p_eg, _ = coint(y, x, trend="c")
    except Exception:
        p_eg = np.nan

    # ADF on residuals (y ~ x with intercept)
    try:
        a, b, _ = _ols_y_on_x(y, x)
        resid = (y - (a + b * x)).dropna()
        if len(resid) < 10 or np.isclose(resid.max() - resid.min(), 0.0):
            p_adf = np.nan
        else:
            _stat, p_adf, *_ = adfuller(resid.values, regression="c", autolag="AIC")
    except Exception:
        p_adf = np.nan

    return p_eg, p_adf


def _last_n(s: pd.Series, n: int) -> pd.Series:
    if len(s) < n:
        return pd.Series(dtype=float)
    return s.iloc[-n:]


def evaluate_pair(
    df_y: pd.DataFrame,
    df_x: pd.DataFrame,
    *,
    y_ticker: str,
    x_ticker: str,
    long_bars: int,
    mid_bars: int,
    short_win: int,
    short_step: int,
    alpha_threshold: float,
    beta_scale: float,
    use_log_for_ci: bool,
) -> Optional[Dict[str, Any]]:
    """评估一对（严格使用 Adj Close）。任何环节不满足条件就返回 None。"""
    try:
        y_full, x_full = _align_adj_close(df_y, df_x, y_ticker=y_ticker, x_ticker=x_ticker)
    except Exception as e:
        print(f"[WARN] Align failed for {y_ticker}-{x_ticker}: {e}")
        return None

    need = max(long_bars, mid_bars, short_win)
    if len(y_full) < need:
        return None

    # Long window
    y_long = _last_n(y_full, long_bars)
    x_long = _last_n(x_full, long_bars)
    if len(y_long) < long_bars or len(x_long) < long_bars:
        return None

    try:
        alpha_hat, beta_hat, r2_adj = _ols_y_on_x(y_long, x_long)
    except Exception as e:
        print(f"[WARN] OLS(long) failed {y_ticker}-{x_ticker}: {e}")
        return None

    p_eg_long, p_adf_long = _eg_adf_pvalues(y_long, x_long, use_log=use_log_for_ci)
    pass_long = (np.isfinite(p_eg_long) and np.isfinite(p_adf_long)
                 and (p_eg_long < alpha_threshold) and (p_adf_long < alpha_threshold))

    # Mid window
    y_mid = _last_n(y_full, mid_bars)
    x_mid = _last_n(x_full, mid_bars)
    if len(y_mid) < mid_bars or len(x_mid) < mid_bars:
        return None
    p_eg_mid, p_adf_mid = _eg_adf_pvalues(y_mid, x_mid, use_log=use_log_for_ci)
    pass_mid = (np.isfinite(p_eg_mid) and np.isfinite(p_adf_mid)
                and (p_eg_mid < alpha_threshold) and (p_adf_mid < alpha_threshold))

    # 短窗稳定性：在 mid 窗内滚动
    if len(y_mid) < short_win:
        return None
    betas: List[float] = []
    passes = 0
    total = 0
    start_max = len(y_mid) - short_win
    for start in range(0, start_max + 1, short_step):
        y_sub = y_mid.iloc[start:start + short_win]
        x_sub = x_mid.iloc[start:start + short_win]
        if len(y_sub) < short_win:
            continue
        total += 1
        try:
            _a, b_s, _ = _ols_y_on_x(y_sub, x_sub)
            betas.append(b_s)
            p_eg_s, p_adf_s = _eg_adf_pvalues(y_sub, x_sub, use_log=use_log_for_ci)
            if np.isfinite(p_eg_s) and np.isfinite(p_adf_s) and (p_eg_s < alpha_threshold) and (p_adf_s < alpha_threshold):
                passes += 1
        except Exception:
            pass

    pass_rate = (passes / total) if total > 0 else 0.0
    std_beta = float(np.std(betas)) if betas else float("nan")
    s_beta = float(1.0 / (1.0 + (std_beta / beta_scale))) if (betas and np.isfinite(std_beta)) else 0.0

    score = float(max(r2_adj, 0.0)) + float(max(pass_rate, 0.0)) + float(max(s_beta, 0.0))

    return dict(
        alpha=alpha_hat,
        beta=beta_hat,
        r2_adj=r2_adj,
        p_eg_long=p_eg_long,
        p_adf_long=p_adf_long,
        p_eg_mid=p_eg_mid,
        p_adf_mid=p_adf_mid,
        pass_long=bool(pass_long),
        pass_mid=bool(pass_mid),
        pass_rate=pass_rate,
        s_beta=s_beta,
        score=score,
    )


# =========================
# 冷却/成员更新 & IO
# =========================
def _read_csv_if_exists(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _write_df(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def apply_cooldown_and_membership(
    as_of: pd.Timestamp,
    results_df: pd.DataFrame,
    outdir: str,
    remove_fail_threshold: int = 5,
    lookback_days_for_remove: int = 10,
    cooldown_days: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    history_path = os.path.join(outdir, "history.csv")
    cooldowns_path = os.path.join(outdir, "cooldowns.csv")

    history_df = _read_csv_if_exists(history_path)
    cooldowns_df = _read_csv_if_exists(cooldowns_path)

    as_of_str = as_of.date().isoformat()

    # 写入今天(as_of)的 eligible（仅 pass_long & pass_mid）
    if not results_df.empty:
        to_append = []
        for _, row in results_df.iterrows():
            to_append.append({
                "date": as_of_str,
                "stock1": row["stock1"],
                "stock2": row["stock2"],
                "eligible": bool(row["pass_long"]) and bool(row["pass_mid"]),
                "alpha": row["alpha"],
                "beta": row["beta"],
                "score": row["score"],
                "pass_rate": row["pass_rate"],
                "s_beta": row["s_beta"],
                "r2_adj": row["r2_adj"],
                "p_eg_long": row["p_eg_long"],
                "p_adf_long": row["p_adf_long"],
                "p_eg_mid": row["p_eg_mid"],
                "p_adf_mid": row["p_adf_mid"],
            })
        history_df = pd.concat([history_df, pd.DataFrame(to_append)], ignore_index=True)

    # 移除过期冷却（支持混合日期格式，如 YYYY-MM-DD 与 YYYY-MM-DD HH:MM:SS）
    if not cooldowns_df.empty and "until_date" in cooldowns_df.columns:
        cooldowns_df["until_date"] = pd.to_datetime(cooldowns_df["until_date"], format="mixed")
        cooldowns_df = cooldowns_df[cooldowns_df["until_date"] > as_of]

    # 应用淘汰与冷却
    current_rows = []
    for _, row in results_df.iterrows():
        s1, s2 = row["stock1"], row["stock2"]

        # 是否在冷却中
        in_cd = False
        if not cooldowns_df.empty:
            mask = (
                (cooldowns_df.get("stock1") == s1) &
                (cooldowns_df.get("stock2") == s2) &
                (cooldowns_df["until_date"] > as_of)
            )
            in_cd = bool(mask.any())

        # 最近 N 天失败统计
        recent = history_df[(history_df["stock1"] == s1) & (history_df["stock2"] == s2)].copy()
        if not recent.empty:
            recent["date"] = pd.to_datetime(recent["date"])
            recent = recent.sort_values("date").tail(lookback_days_for_remove)
            fails = int((~recent["eligible"].astype(bool)).sum())
        else:
            fails = 0

        should_remove = fails >= remove_fail_threshold
        eligible_today = bool(row["pass_long"]) and bool(row["pass_mid"]) and (not in_cd) and (not should_remove)

        # 触发冷却
        if should_remove and (not in_cd):
            until = as_of + pd.Timedelta(days=cooldown_days)
            cooldowns_df = pd.concat([
                cooldowns_df,
                pd.DataFrame([{
                    "stock1": s1,
                    "stock2": s2,
                    "started_on": as_of.date().isoformat(),
                    "until_date": until.date().isoformat(),
                    "reason": f"{fails} fails in last {lookback_days_for_remove} days"
                }])
            ], ignore_index=True)

        if eligible_today:
            current_rows.append(row.to_dict())

    _write_df(history_df, history_path)
    _write_df(cooldowns_df, cooldowns_path)

    return results_df, pd.DataFrame(current_rows), cooldowns_df


# =========================
# 日期解析与主流程
# =========================
def _resolve_asof_and_range(cfg: Dict[str, Any], long_bars: int, mid_bars: int, short_win: int) -> Tuple[pd.Timestamp, str, str]:
    """
    返回 (as_of, start_str, end_str)
    - as_of：用于快照/冷却的“今天”（= 实际使用的数据截止日）
    - start：若未配置则按需要的 bars 粗略回溯（bars*2 + 30 天）
    - end：未配置则为今天；若写了未来日期则截断为今天
    """
    today = pd.Timestamp.today().normalize()
    end_cfg = cfg.get("end")
    if end_cfg:
        end = pd.to_datetime(end_cfg).normalize()
        if end > today:
            end = today
    else:
        end = today

    if cfg.get("start"):
        start = pd.to_datetime(cfg["start"]).normalize()
    else:
        need_bars = max(long_bars, mid_bars, short_win)
        # 交易日 -> 日历天 粗略映射：*2 并加一点冗余
        lookback_days = int(need_bars * 2.0 + 30)
        start = end - pd.Timedelta(days=lookback_days)

    if start >= end:
        raise ValueError(f"[date] start({start.date()}) must be earlier than end({end.date()})")

    return end, start.date().isoformat(), end.date().isoformat()


def build_pool(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    universe = cfg.get("universe", {}) or {}
    screen = cfg.get("screening", {}) or {}

    long_bars   = int(screen.get("long_lookback_bars", 365))
    mid_bars    = int(screen.get("mid_lookback_bars", 120))
    short_win   = int(screen.get("short_window_bars", 90))
    short_step  = int(screen.get("short_step_bars", 5))
    alpha_th    = float(screen.get("alpha", 0.05))
    beta_scale  = float(screen.get("beta_scale", 0.2))
    use_log_ci  = bool(screen.get("use_log_for_ci", True))

    as_of, start, end = _resolve_asof_and_range(cfg, long_bars, mid_bars, short_win)

    pairs = make_pairs(universe)
    needed = sorted({t for c in pairs for t in c})
    print(f"[INFO] Preloading {len(needed)} tickers (Adj Close only) in range [{start}, {end}] ...")

    # 预下载
    cache: Dict[str, pd.DataFrame] = {}
    for t in needed:
        try:
            df = load_ohlcv(t, start=start, end=end)
            _ = select_adj_close(df, ticker=t)  # 若 Adj Close 全 NaN，抛异常并上层跳过
            cache[t] = df
        except Exception as e:
            print(f"[WARN] Skip ticker {t}: {e}")

    rows: List[Dict[str, Any]] = []
    for s1, s2 in pairs:
        if s1 not in cache or s2 not in cache:
            print(f"[WARN] Skip pair {s1}-{s2}: data missing in cache")
            continue
        metrics = evaluate_pair(
            cache[s1], cache[s2],
            y_ticker=s1, x_ticker=s2,
            long_bars=long_bars,
            mid_bars=mid_bars,
            short_win=short_win,
            short_step=short_step,
            alpha_threshold=alpha_th,
            beta_scale=beta_scale,
            use_log_for_ci=use_log_ci,
        )
        if metrics is None:
            continue
        rows.append({
            "date": as_of.date().isoformat(),  # 使用数据截止日
            "stock1": s1,
            "stock2": s2,
            **metrics,
        })

    results_df = pd.DataFrame(rows)
    if results_df.empty:
        print("[INFO] No valid pairs for this as_of date.")
        return results_df, results_df, pd.DataFrame()

    outdir = (cfg.get("output", {}) or {}).get("outdir", os.path.join("data", "pairs_pool"))
    snapshot_df, current_df, cooldowns_df = apply_cooldown_and_membership(
        as_of, results_df, outdir,
        remove_fail_threshold=int(screen.get("remove_fail_threshold", 5)),
        lookback_days_for_remove=int(screen.get("lookback_days_for_remove", 10)),
        cooldown_days=int(screen.get("cooldown_days", 20)),
    )

    ts = as_of.strftime("%Y%m%d")
    snapshots_dir = os.path.join(outdir, "snapshots")
    os.makedirs(snapshots_dir, exist_ok=True)
    snapshot_path = os.path.join(snapshots_dir, f"snapshot_{ts}.csv")
    current_path = os.path.join(outdir, "current.csv")
    _write_df(snapshot_df, snapshot_path)
    _write_df(current_df, current_path)
    print(f"[OK] Snapshot -> {snapshot_path}")
    print(f"[OK] Current pool -> {current_path}  (rows={len(current_df)})")

    return snapshot_df, current_df, cooldowns_df


def main():
    parser = argparse.ArgumentParser(description="Build cointegration screening pool (Adj Close only)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    build_pool(cfg)


if __name__ == "__main__":
    main()
