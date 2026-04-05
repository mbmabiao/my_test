# Excel Export Columns - Detailed Documentation

## Overview
The strategy now exports comprehensive daily details to Excel/CSV for debugging and analysis.

## Column Definitions

### Portfolio Status Columns
| Column | Description | Notes |
|--------|-------------|-------|
| `date` | Trading date | - |
| `price` | Adjusted close price | Uses `Adj Close` or auto-adjusted close |
| `position_size` | Number of shares held | Positive = long, Negative = short, 0 = flat |
| `position_value` | Market value of position | `position_size × price` |
| `cash` | Available cash in account | - |
| `total_value` | Total portfolio value | `cash + position_value` |
| `exposure` | Actual exposure ratio | `position_value / total_value` |
| `target_exposure` | Target exposure from strategy | Only updated on rebalance days |
| `pnl` | Cumulative P&L | `total_value - starting_cash` |

### Return Calculations
| Column | Description | Formula | Notes |
|--------|-------------|---------|-------|
| `return` | Simple return | `(price_t / price_{t-1}) - 1` | Daily simple return |
| `log_return` | Logarithmic return | `ln(price_t / price_{t-1})` | Daily log return (used in strategy) |

### EWMA Volatility Details
| Column | Description | Formula | Notes |
|--------|-------------|---------|-------|
| `ewma_var_daily` | EWMA variance (daily) | `λ × var_{t-1} + (1-λ) × r²_{t-1}` | NOT annualized, uses lag-1 return |
| `ewma_sigma_ann` | Annualized volatility | `sqrt(days_in_year × ewma_var_daily)` | Typically `sqrt(261 × var_daily)` |

Where:
- `λ = CoM / (1 + CoM)` (e.g., CoM=60 → λ≈0.9836)
- `r_{t-1}²` is the squared return from previous bar (no look-ahead)

### Momentum Signal Details
| Column | Description | Formula | Notes |
|--------|-------------|---------|-------|
| `momentum_cumret` | Cumulative return for signal | `Σ(returns over lookback window)` | Uses log returns if `use_log_return=True` |
| `signal` | Position direction | `sign(momentum_cumret)` | +1 = long, -1 = short, 0 = flat |

Where:
- Lookback window = `momentum_months × days_in_month` (e.g., 12 months × 21 days = 252 trading days)
- **Important**: Signal uses returns up to t-1 to avoid look-ahead bias

## Example Row Interpretation

```
date: 2024-01-15
price: 450.25
position_size: 100
position_value: 45025.00
cash: 5000.00
total_value: 50025.00
exposure: 0.90
target_exposure: 0.95
pnl: 25.00
return: 0.0123
log_return: 0.0122
ewma_var_daily: 0.0002
ewma_sigma_ann: 0.2286
momentum_cumret: 0.156
signal: 1
```

**Interpretation:**
- Holding 100 shares at $450.25, worth $45,025
- Total portfolio value: $50,025 (with $5k cash)
- Currently exposed at 90%, targeting 95%
- Made $25 cumulative profit
- Today's return: +1.23% (log: +1.22%)
- Current annualized volatility: ~22.86%
- 12-month momentum: +15.6% → Long signal (+1)

## Debugging Use Cases

### 1. Verify EWMA Calculation
Check that `ewma_var_daily` updates smoothly and responds to volatility changes:
```
Plot: ewma_sigma_ann over time
Expected: Increases during volatile periods, decreases during calm periods
```

### 2. Verify Momentum Signal Logic
Check that `signal` flips when `momentum_cumret` crosses zero:
```
Filter rows where signal changes
Verify: momentum_cumret ≈ 0 at flip points
```

### 3. Verify Position Sizing
Check that `target_exposure` matches formula:
```
target_exposure = signal × (volatility_target / ewma_sigma_ann)
Example: signal=1, vol_target=0.40, sigma_ann=0.25
         → target = 1 × (0.40 / 0.25) = 1.60
```

### 4. Check for Look-Ahead Bias
Verify that all calculations use t-1 data:
```
- ewma_var_daily at time t uses r²_{t-1}
- momentum_cumret at time t uses returns up to t-1
- Order placed at time t will execute at t+1 (if cheat-on-close enabled, fills at t close)
```

### 5. Track Rebalancing
Identify rebalance days:
```
Filter: rows where target_exposure changes
Expected: Every 21 trading days (or configured holding_period_days)
```

## Notes

1. **First Bar**: First row will have `None` for return/log_return (no previous bar)
2. **EWMA Warmup**: `ewma_var_daily` takes time to stabilize (typically 60-120 bars with CoM=60)
3. **Signal Lag**: Signal may be `None` until sufficient data for momentum window (e.g., 252+ bars)
4. **Exposure Mismatch**: `exposure` (actual) may differ from `target_exposure` due to:
   - Order fills at next bar
   - Price movements between rebalance
   - Commission/slippage

## File Location
Excel/CSV files are saved to:
```
outputs/trend_follow_{ticker}_{timestamp}.xlsx
outputs/trend_follow_{ticker}_{timestamp}.csv  (fallback if openpyxl unavailable)
```

