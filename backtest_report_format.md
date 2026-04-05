# Backtest Report Format

## Overview
After each backtest run, the system generates a comprehensive terminal report that is displayed on screen and saved to a `.txt` file.

## Report Structure

### Header Section
```
============================================================
=== Trend Follow Backtest Report ===
============================================================
```

### Basic Information
- **Ticker**: Asset symbol (e.g., SPY, AAPL)
- **Date Range**: Start and end dates of backtest
- **Starting Cash**: Initial capital
- **Commission**: Trading commission rate
- **Leverage**: Broker leverage setting (if any)
- **Short Selling**: Whether short positions are enabled

### Strategy Parameters
- **Momentum Months**: Lookback period for trend signal (in months)
- **EWMA CoM**: Center of Mass for exponential weighted moving average
- **Holding Period Days**: Rebalance frequency (days between rebalances)
- **Exposure Cap**: Maximum absolute exposure/leverage
- **Volatility Target**: Target annualized volatility
- **Signal Long Threshold**: Cumulative return threshold to go long
- **Signal Short Threshold**: Cumulative return threshold to go short
- **ATR Period**: Average True Range calculation period
- **ATR Multiplier**: Stop-loss distance in ATR multiples

### Performance Metrics

#### 1. Sharpe Ratio (Annualized)
- **Formula**: `(Annualized Return - Risk Free Rate) / Annualized Volatility`
- **Interpretation**: 
  - `> 1.0`: Good risk-adjusted return
  - `> 2.0`: Excellent risk-adjusted return
  - `< 0`: Strategy loses money
- **Note**: Backtrader's SharpeRatio_A assumes risk-free rate = 0

#### 2. Annualized Return
- **Formula**: Geometric mean return scaled to one year
- **Display**: Percentage (e.g., 15.23%)
- **Interpretation**: Average yearly return if strategy continues performing similarly

#### 3. Total Return
- **Formula**: `(Final Portfolio Value / Initial Capital) - 1`
- **Display**: Percentage over entire backtest period
- **Interpretation**: Total profit/loss as percentage of starting capital

#### 4. Hit Ratio
- **Formula**: `(Number of Positive Return Days) / (Total Trading Days)`
- **Display**: Percentage (e.g., 52.34%)
- **Interpretation**: 
  - `> 50%`: More winning days than losing days
  - `< 50%`: More losing days, but can still be profitable if winners are larger
- **Note**: Calculated on daily returns from TimeReturn analyzer

#### 5. Max Drawdown (MDD)
- **Formula**: Maximum peak-to-trough decline in portfolio value
- **Display**: Percentage (e.g., 18.45%)
- **Interpretation**: 
  - Worst-case loss from any peak
  - Lower is better (less risk)
  - Important for position sizing and risk management

#### 6. Calmar Ratio
- **Formula**: `Annualized Return / Max Drawdown`
- **Display**: Ratio (e.g., 1.234)
- **Interpretation**: 
  - `> 1.0`: Return exceeds max drawdown
  - `> 3.0`: Excellent risk-adjusted performance
  - Higher is better
- **Use Case**: Compare strategies with similar returns but different risk profiles

### Output Files
Lists paths to generated files:
- **Chart**: PNG file with equity curve and price overlay
- **Excel/CSV**: Daily portfolio details spreadsheet
- **Report**: This text file

## Example Report

```
============================================================
=== Trend Follow Backtest Report ===
============================================================

Ticker:                 SPY
Date Range:             2020-01-01 -> latest
Starting Cash:          $10,000.00
Commission:             0.10%
Leverage:               2.0
Short Selling:          Enabled

--- Strategy Parameters ---
Momentum Months:        6
EWMA CoM:               60
Holding Period Days:    21
Exposure Cap:           2.0
Volatility Target:      20.0%
Signal Long Threshold:  +0.05
Signal Short Threshold: -0.05
ATR Period:             14
ATR Multiplier:         3.0

--- Performance Metrics ---
Sharpe Ratio (ann.):    1.234
Annualized Return:      15.67%
Total Return:           82.45%
Hit Ratio:              54.32%
Max Drawdown:           12.34%
Calmar Ratio:           1.270

--- Output Files ---
Chart:                  outputs/trend_follow_SPY_20260126_120000.png
Excel:                  outputs/trend_follow_SPY_20260126_120000.xlsx
Report:                 outputs/trend_follow_SPY_20260126_120000.txt

============================================================
```

## File Naming Convention

All output files use the same base name pattern:
```
trend_follow_{TICKER}_{YYYYMMDD_HHMMSS}
```

Example:
- `trend_follow_SPY_20260126_120000.png` - Chart
- `trend_follow_SPY_20260126_120000.xlsx` - Daily data
- `trend_follow_SPY_20260126_120000.txt` - Report

## Usage

Report is automatically generated and saved after each backtest run. No additional flags needed.

To review a past report:
```bash
cat outputs/trend_follow_SPY_20260126_120000.txt
```

## Notes

1. **N/A Values**: If a metric cannot be calculated (e.g., insufficient data), it displays as "N/A"
2. **Decimal Precision**: 
   - Ratios: 3 decimal places
   - Percentages: 2 decimal places
   - Currency: 2 decimal places
3. **Encoding**: Report files use UTF-8 encoding
4. **Line Width**: Report is formatted for 60-character width for readability

## Integration with Excel Export

The TXT report complements the Excel export:
- **TXT Report**: High-level summary metrics for quick review
- **Excel File**: Detailed daily breakdown for deep analysis and debugging

Both files are generated simultaneously and share the same timestamp.

