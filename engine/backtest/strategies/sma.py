import backtrader as bt

class SmaCross(bt.Strategy):
    """Simple Moving Average Crossover Strategy"""
    
    params = (
        ('fast', 10),
        ('slow', 20),
    )
    
    def __init__(self):
        # Calculate moving averages
        self.sma_fast = bt.indicators.SimpleMovingAverage(
            self.data.close, period=self.params.fast
        )
        self.sma_slow = bt.indicators.SimpleMovingAverage(
            self.data.close, period=self.params.slow
        )
        
        # Create crossover signal
        self.crossover = bt.indicators.CrossOver(self.sma_fast, self.sma_slow)
        
    def next(self):
        if not self.position:  # No position
            if self.crossover > 0:  # Fast SMA crosses above slow SMA
                self.buy()
                print(f"BUY signal at {self.data.datetime.date(0)} - Price: {self.data.close[0]:.2f}")
                
        else:  # Have position
            if self.crossover < 0:  # Fast SMA crosses below slow SMA
                self.close()
                print(f"SELL signal at {self.data.datetime.date(0)} - Price: {self.data.close[0]:.2f}")
    
    def notify_trade(self, trade):
        if trade.isclosed:
            print(f"Trade closed: PnL = {trade.pnl:.2f}")
