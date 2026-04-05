import backtrader as bt, yfinance as yf, pandas as pd
from strategies.sma import SmaCross

def load_df(ticker="YINN", start="2022-01-01"):
    df = yf.download(ticker, start=start, auto_adjust=True)
    df.index = pd.to_datetime(df.index)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def print_analyzers(strat):
    # Sharpe
    sharpe = strat.analyzers.sharpe.get_analysis()
    if isinstance(sharpe, dict):
        sharpe = sharpe.get('sharperatio')
    print(f"Sharpe Ratio: {sharpe}")

    # Drawdown
    drawdown = strat.analyzers.drawdown.get_analysis()
    print("\nDrawdown:")
    print(f"  Current: {drawdown.get('drawdown'):.2f}% (${drawdown.get('moneydown'):.2f})")
    print(f"  Max: {drawdown.get('max', {}).get('drawdown'):.2f}% "
          f"(${drawdown.get('max', {}).get('moneydown'):.2f})")

    # Trade Stats
    trades = strat.analyzers.trades.get_analysis()
    print("\nTrade Stats:")
    total = trades.get('total', {})
    pnl = trades.get('pnl', {}).get('net', {})
    won = trades.get('won', {})
    lost = trades.get('lost', {})
    print(f"  Total trades: {total.get('total')}  (Closed: {total.get('closed')}, Open: {total.get('open')})")
    print(f"  Wins: {won.get('total')}  Losses: {lost.get('total')}")
    print(f"  Net PnL: {pnl.get('total'):.2f}  |  Avg per trade: {pnl.get('average'):.2f}")

if __name__ == "__main__":
    df = load_df("YINN", "2022-01-01")
    data = bt.feeds.PandasData(dataname=df)

    cerebro = bt.Cerebro()
    cerebro.adddata(data)
    cerebro.addstrategy(SmaCross, fast=10, slow=20)
    #cerebro.addsizer(bt.sizers.FixedSize, stake=10)
    cerebro.addsizer(bt.sizers.PercentSizer, percents=50)
    cerebro.broker.setcash(10000)
    cerebro.broker.setcommission(commission=0.001)
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')

    results=cerebro.run()
    strat = results[0]
    print_analyzers(strat)
    cerebro.plot()
    
