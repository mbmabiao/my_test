# test_yf_adj.py
import argparse
import time
import numpy as np
import pandas as pd
import yfinance as yf

def fetch(ticker: str, start: str | None, end: str | None, auto_adjust: bool) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if not df.empty:
        df.index = pd.to_datetime(df.index)
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
    return df

def check_ticker(ticker: str, start: str | None, end: str | None):
    print(f"\n=== {ticker} ===")
    # 方式1：希望直接得到 Adj Close
    df0 = fetch(ticker, start, end, auto_adjust=False)
    has_adj = ("Adj Close" in df0.columns) and not df0["Adj Close"].isna().all()
    print(f"[auto_adjust=False] rows={len(df0)} cols={list(df0.columns)} | has 'Adj Close'={has_adj}")

    # 方式2：拿调整后的 Close（yfinance 会把分红拆股都计入）
    time.sleep(0.2)  # 轻微退避，避免限流
    df1 = fetch(ticker, start, end, auto_adjust=True)
    has_close = ("Close" in df1.columns) and not df1["Close"].isna().all()
    print(f"[auto_adjust=True ] rows={len(df1)} cols={list(df1.columns)} | has 'Close'={has_close}")

    # 一致性校验：Adj Close vs (auto_adjust=True 的 Close)
    if has_adj and has_close:
        s0 = pd.to_numeric(df0["Adj Close"], errors="coerce")
        s1 = pd.to_numeric(df1["Close"], errors="coerce").reindex(s0.index)
        both = pd.concat([s0.rename("adj"), s1.rename("adj2")], axis=1).dropna()
        if both.empty:
            print("-> 无可比重叠区间。")
        else:
            rel_err = np.abs(both["adj"] - both["adj2"]) / np.maximum(np.abs(both["adj"]), 1e-12)
            print(f"-> 对齐样本数={len(both)}, max相对误差={rel_err.max():.6g}, median相对误差={rel_err.median():.6g}")
    elif not has_adj and has_close:
        print("-> 无 'Adj Close'，但 auto_adjust=True 提供了调整后的 'Close'（可当作 Adj Close 使用）。")
    elif has_adj and not has_close:
        print("-> 有 'Adj Close'，但 auto_adjust=True 未提供 'Close'（少见）。")
    else:
        print("-> 两种方式都没拿到可用价格（可能是ticker/区间无数据或网络问题）。")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+", help="股票代码，例如 AAPL MSFT NVDA 或 0700.HK 600519.SS")
    ap.add_argument("--start", default="2020-01-01", help="开始日期，默认 2020-01-01")
    ap.add_argument("--end", default=None, help="结束日期，默认到最新（今天）")
    args = ap.parse_args()
    for t in args.tickers:
        try:
            check_ticker(t, args.start, args.end)
        except Exception as e:
            print(f"\n=== {t} ===")
            print(f"下载/解析失败：{e}")

if __name__ == "__main__":
    main()

