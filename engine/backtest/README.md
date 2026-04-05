## Backtest Module

This folder contains a reusable backtesting runner, a production-ready pairs trading strategy, and a batch driver for parameter sweeps.

### Files covered
- `bt_runner.py`: Library to run a single backtest programmatically.
- `strategies/pairs.py`: Mean-reversion pairs trading strategy with cointegration checks.
- `test.py`: Batch backtest driver that sweeps parameter grids and generates reports.

---

## 1) bt_runner.py

Library-style entry point for running one backtest with Backtrader. Key pieces:

- `load_df(ticker, start, end, auto_adjust=True, interval='1d')`
  - Downloads OHLCV via `yfinance`, normalizes columns and index.

- `make_feeds(data_or_tickers, start, end)`
  - Accepts a list of tickers or preloaded `pandas.DataFrame` objects and returns Backtrader data feeds.

- `add_default_analyzers(cerebro)` and `analyzers_to_dict(strat)`
  - Adds Sharpe, drawdown, trades, and returns analyzers and converts results to a flat dict.

- `run_backtest(data_or_tickers, strategy_cls, **kwargs) -> dict`
  - Core function to execute a single run. Important kwargs:
    - `start`, `end`, `cash`, `commission`
    - `sizer`: `'none' | 'percent' | 'fixed'` (default `'none'`)
    - `sizer_kwargs`: for percent/fixed sizers
    - `use_coc`: Cheat-On-Close execution toggle (default `True`)
    - `plot`: whether to plot after run
    - `**strategy_kwargs`: forwarded to the strategy (e.g., `lookback`, `entry`, `exit`, etc.)

Example (Python):

```python
from engine.backtest.bt_runner import run_backtest
from engine.backtest.strategies.pairs import PairTrading

result = run_backtest(
    data_or_tickers=["MSFT", "AAPL"],
    strategy_cls=PairTrading,
    start="2020-01-01",
    cash=10000,
    commission=0.001,
    sizer="none",
    use_coc=True,
    lookback=20, entry=2.0, exit=0.5,
    dynamic_hedge=True, hedge_lookback=90, hedge_freq=5,
    ci_test="eg", ci_lookback=150, ci_alpha=0.05, ci_freq=5, ci_confirm=2,
    breakdown_exit=True, cooldown_bars=20,
    gross_exposure=1.0,
)
print(result)
```

Running the module directly (`python engine/backtest/bt_runner.py`) executes a demo using `PairTrading`.

---

## 2) strategies/pairs.py (PairTrading)

Pairs trading strategy that:
- Estimates hedge ratio via OLS (optionally dynamic) and builds the spread \(y - (alpha + beta x)\).
- Generates entries when z-score of the spread exceeds `entry` and exits when it reverts below `exit`.
- Periodically checks cointegration (`Engle–Granger` or `ADF on residual`) and can force exit and cooldown on breakdown.
- Uses target weights (`order_target_percent`) based on `gross_exposure` and current hedge.

Key parameters (defaults in parentheses):
- Signal: **lookback (20)**, **entry (2.0)**, **exit (0.5)**
- Hedge: **dynamic_hedge (False)**, **hedge_lookback (60)**, **hedge_freq (5)**, fallback **hedge_ratio (1.0)**
- Cointegration: **ci_test ('eg'|'adf') ('eg')**, **ci_lookback (120)**, **ci_alpha (0.05)**, **ci_freq (5)**, **ci_confirm (1)**
- Breakdown handling: **breakdown_exit (True)**, **cooldown_bars (20)**
- Stability: **use_log_for_ci (True)**, **min_std (1e-8)**
- Sizing: **gross_exposure (1.0)**

Runtime attributes exposed to analyzers and logs:
- `current_alpha`, `current_hedge`, `last_ci_pvalue`, `cointegrated`

Notes:
- Requires exactly two data feeds (pair). Ensure both have sufficient clean data.
- With `use_coc=True` (broker cheat-on-close), signals on bar close execute at close for daily bars.

---

## 3) test.py (Batch backtest driver)

CLI tool to sweep parameter grids across many ticker combinations and produce reports.

Usage:

```bash
python engine/backtest/test.py --config engine/backtest/config.yaml --workers 0
# Use --workers > 1 for parallel runs (Windows uses spawn)
```

Config (`engine/backtest/config.yaml`) highlights:
- Time and broker: `start`, `end`, `cash`, `commission`, `use_coc`, `sizer`, `sizer_kwargs`
- Universe:
  - `tickers`: list of symbols
  - `combo_size`: size of combinations (2 for pairs)
  - `explicit_combos`: optional explicit list of combos (overrides combinations)
- Strategy grid (forwarded to `PairTrading`):
  - `params`: lists or scalars; Cartesian product builds the sweep
- Selection and filtering:
  - `order_by`: e.g., `['sharpe_a', 'rnorm100']` (descending)
  - `filters`: e.g., `min_trades`, `min_sharpe`, `max_drawdown_pct`, `require_cointegration`
- Output:
  - `outdir`: root output folder (timestamped subfolders are created)
  - `save_raw_csv`, `save_markdown`, `save_html`

Outputs:
- CSV of all runs, Markdown and HTML summaries, plus a "best per combo" view.

Practical tips:
- Preloading: the driver pre-downloads all required tickers once to reduce repeated I/O.
- Data source: `yfinance` has rate limits; tune `--workers` accordingly.
- On Windows, parallel mode uses "spawn"; ensure imports stay under `if __name__ == "__main__":` in custom scripts.

---

## Dependencies

Install the minimal requirements:

```bash
pip install backtrader yfinance pandas statsmodels pyyaml
```

---

## Quick recipes

- Single pair ad-hoc run via library:
```python
from engine.backtest.bt_runner import run_backtest
from engine.backtest.strategies.pairs import PairTrading
print(run_backtest(["MSFT", "AAPL"], PairTrading, start="2020-01-01", lookback=20, entry=2.0, exit=0.5))
```

- Batch sweep with config:
```bash
python engine/backtest/test.py --config engine/backtest/config.yaml --workers 4
```


