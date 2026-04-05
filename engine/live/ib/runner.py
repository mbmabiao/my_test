import backtrader as bt
import yaml
import pandas as pd
from pathlib import Path
from ib_insync import *
from threading import Thread
import time
from engine.backtest.strategies.sma import SmaCross

CFG = Path(__file__).parents[3] / "configs" / "broker.ib.yaml"

def load_cfg():
    with open(CFG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class IBDataFeed(bt.feeds.PandasData):
    """Custom data feed that works with ib-insync data"""
    
    params = (
        ('datetime', None),
        ('open', -1),
        ('high', -1),
        ('low', -1),
        ('close', -1),
        ('volume', -1),
        ('openinterest', -1),
    )

def get_historical_data(ib, symbol, timeframe_str, compression):
    """Get historical data using ib-insync"""
    try:
        # Parse symbol (format: AAPL-STK-SMART-USD)
        parts = symbol.split('-')
        ticker = parts[0]
        sec_type = parts[1] if len(parts) > 1 else 'STK'
        exchange = parts[2] if len(parts) > 2 else 'SMART'
        currency = parts[3] if len(parts) > 3 else 'USD'
        
        # Create contract
        if sec_type == 'STK':
            contract = Stock(ticker, exchange, currency)
        else:
            contract = Contract(symbol=ticker, secType=sec_type, exchange=exchange, currency=currency)
        
        # Determine duration and bar size
        if timeframe_str.lower() == 'daily':
            duration = '30 D'
            bar_size = '1 day'
        else:
            duration = '10 D'  # 2 days of minute data
            bar_size = f'{compression} mins'
        
        # Get historical data
        bars = ib.reqHistoricalData(
            contract,
            endDateTime='',
            durationStr=duration,
            barSizeSetting=bar_size,
            whatToShow='MIDPOINT',
            useRTH=True,
            formatDate=1
        )
        
        if bars:
            # Convert to pandas DataFrame
            df = util.df(bars)
            df.set_index('date', inplace=True)
            df.index = pd.to_datetime(df.index)
            return df
        else:
            print(f"❌ No historical data received for {symbol}")
            return None
            
    except Exception as e:
        print(f"❌ Error getting historical data for {symbol}: {e}")
        return None

if __name__ == "__main__":
    cfg = load_cfg()
    ib_cfg = cfg["ib"]
    
    print(f"🔗 Connecting to IBKR {ib_cfg['host']}:{ib_cfg['port']} (client_id={ib_cfg['client_id']}) ...")
    
    # Connect to IB using ib-insync
    ib = IB()
    try:
        ib.connect(ib_cfg["host"], ib_cfg["port"], clientId=ib_cfg["client_id"])
        print("✅ Connected to IBKR successfully")
        
        # Setup Backtrader
        cerebro = bt.Cerebro()
        
        # Add data feeds
        for symbol in cfg["symbols"]:
            print(f"📊 Getting historical data for {symbol}...")
            df = get_historical_data(ib, symbol, cfg.get("timeframe", "minutes"), cfg.get("compression", 5))
            
            if df is not None and not df.empty:
                # Create data feed
                data = IBDataFeed(dataname=df)
                cerebro.adddata(data, name=symbol)
                print(f"✅ Added {len(df)} bars for {symbol}")
            else:
                print(f"⚠️ Skipping {symbol} - no data available")
        
        # Setup broker (paper trading simulation)
        cerebro.broker.setcash(cfg.get("cash", 10000))
        cerebro.broker.setcommission(commission=cfg.get("commission", 0.001))
        cerebro.addsizer(bt.sizers.FixedSize, stake=cfg.get("stake", 10))
        
        # Add strategy
        cerebro.addstrategy(SmaCross, fast=10, slow=20)
        
        # Add analyzers
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")
        
        print("🚀 Starting backtest with historical data...")
        print("=" * 50)
        
        # Run backtest
        results = cerebro.run()
        
        # Print results
        print("=" * 50)
        print("📊 BACKTEST RESULTS")
        print("=" * 50)
        
        strategy = results[0]
        
        # Trade analysis
        trades = strategy.analyzers.trades.get_analysis()
        print(f"Total trades: {trades.total.total if 'total' in trades else 0}")
        if 'won' in trades:
            print(f"Winning trades: {trades.won.total}")
            print(f"Losing trades: {trades.lost.total}")
            print(f"Win rate: {trades.won.total / trades.total.total * 100:.1f}%")
        
        # Portfolio value
        print(f"Starting Portfolio Value: ${cfg.get('cash', 10000):,.2f}")
        print(f"Final Portfolio Value: ${cerebro.broker.getvalue():,.2f}")
        print(f"Total Return: ${cerebro.broker.getvalue() - cfg.get('cash', 10000):,.2f}")
        
        # Sharpe ratio
        sharpe = strategy.analyzers.sharpe.get_analysis()
        if 'sharperatio' in sharpe and sharpe['sharperatio'] is not None:
            print(f"Sharpe Ratio: {sharpe['sharperatio']:.3f}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        if ib.isConnected():
            ib.disconnect()
            print("🔌 Disconnected from IBKR")
