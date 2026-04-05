import backtrader as bt, yfinance as yf, pandas as pd

def load_df(ticker="399300.SZ", start="2025-11-01"):
    df = yf.download(ticker, start=start, auto_adjust=True)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


if __name__ == "__main__":
    df = load_df()
    print(df)