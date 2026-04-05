import os
import pandas as pd
import yfinance as yf
from typing import Optional, List
from configs.cta import DATA_RAW_DIR, DEFAULT_TICKERS, DEFAULT_START

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def try_download(ticker: str, start: str) -> Optional[pd.DataFrame]:
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if isinstance(df, pd.DataFrame) and not df.empty:
        df.index = pd.to_datetime(df.index)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        # 规范列名
        cols_map = {c: c.capitalize() for c in df.columns}
        df = df.rename(columns=cols_map)
        # 确保存在基本列
        needed = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        for col in needed:
            if col not in df.columns:
                df[col] = pd.NA
        return df
    return None

def download_to_csv(
    tickers: Optional[List[str]] = None,
    start: str = DEFAULT_START,
    out_dir: str = DATA_RAW_DIR
) -> str:
    """
    依次尝试tickers，下载第一个可用数据并保存为CSV，返回保存路径。
    """
    ensure_dir(out_dir)
    tickers = tickers or DEFAULT_TICKERS
    last_err = None
    for tk in tickers:
        try:
            df = try_download(tk, start)
            if df is not None and len(df) > 0:
                out_path = os.path.join(out_dir, f"{tk.replace('.', '_')}.csv")
                df.to_csv(out_path, index=True)
                print(f"[download] saved: {out_path} (rows={len(df)})")
                return out_path
            else:
                print(f"[download] no data for {tk}")
        except Exception as e:
            last_err = e
            print(f"[download] error for {tk}: {e}")
    raise RuntimeError(f"Failed to download any ticker from {tickers}. Last error: {last_err}")

if __name__ == "__main__":
    download_to_csv()