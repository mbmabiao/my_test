import os
import sys
import argparse
import datetime
from typing import Optional

import pandas as pd
import matplotlib.pyplot as plt
import backtrader as bt

try:
    import openpyxl
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False
    print("Warning: openpyxl not installed. Excel export will be skipped.")

# Robust local imports (allow running from project root or this folder)
try:
    from bt_runner import load_df
except ImportError:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from bt_runner import load_df

try:
    from strategies.trend_follow import TrendVolTarget21D
except ImportError:
    from engine.backtest.strategies.trend_follow import TrendVolTarget21D  # type: ignore


def nowstamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def run_once(
    ticker: str,
    start: str,
    end: Optional[str],
    cash: float,
    commission: float,
    leverage: Optional[float],
    shortcash: bool,
    interest: Optional[float],
    interest_long: Optional[bool],
    # Strategy params (scalars)
    momentum_months: int,
    ewma_com: int,
    holding_period_days: int,
    exposure_cap: float,
    volatility_target: float,
    signal_long_threshold: float,
    signal_short_threshold: float,
    atr_period: int,
    atr_mult: float,
    days_in_month: int,
    days_in_year: int,
    print_rebalance: bool,
    debug: bool,
    outdir: str,
) -> str:
    # Load adjusted OHLCV (Close is adjusted when auto_adjust=True)
    df = load_df(ticker=ticker, start=start, end=end, auto_adjust=True, interval="1d")

    cerebro = bt.Cerebro(stdstats=True)
    datafeed = bt.feeds.PandasData(dataname=df, name=ticker)
    cerebro.adddata(datafeed)

    # Exposure cap controls the strategy target (order_target_percent is clipped in the strategy).
    # Broker leverage controls margin/borrowing ability (whether target > 1 can be executed).
    exposure_cap_used = float(exposure_cap)
    broker_leverage_used = float(leverage) if leverage is not None else float(exposure_cap_used)
    # Ensure broker leverage is not below cap; otherwise orders may be rejected even though the strategy clips.
    broker_leverage_used = max(broker_leverage_used, exposure_cap_used)

    cerebro.addstrategy(
        TrendVolTarget21D,
        momentum_horizons_months=(1, 3, int(momentum_months)),
        days_in_month=days_in_month,
        ewma_com=ewma_com,
        days_in_year=days_in_year,
        holding_period_days=holding_period_days,
        volatility_target=volatility_target,
        exposure_cap=exposure_cap_used,
        signal_long_threshold=signal_long_threshold,
        signal_short_threshold=signal_short_threshold,
        atr_period=atr_period,
        atr_mult=atr_mult,
        print_rebalance=print_rebalance,
        debug=bool(debug),
    )

    # Analyzers: Sharpe (annualised), DrawDown, Returns (summary), TimeReturn (bar returns series)
    cerebro.addanalyzer(bt.analyzers.SharpeRatio_A, _name="sharpe_a")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn")

    # Broker configuration
    cerebro.broker.setcash(cash)
    sc_kwargs = dict(commission=commission)
    # Implement symmetric, price-based margin so target exposure > 1 can be executed for both long/short.
    # With automargin = 1/leverage, margin per share becomes price/leverage (2x -> 50% margin).
    sc_kwargs["stocklike"] = False
    sc_kwargs["leverage"] = float(broker_leverage_used)
    sc_kwargs["automargin"] = 1.0 / float(broker_leverage_used)
    if interest is not None:
        sc_kwargs["interest"] = float(interest)
    if interest_long is not None:
        sc_kwargs["interest_long"] = bool(interest_long)
    cerebro.broker.setcommission(**sc_kwargs)
    if shortcash and hasattr(cerebro.broker, "set_shortcash"):
        cerebro.broker.set_shortcash(True)

    cerebro.broker.set_coc(True)  # daily cheat-on-close recommended

    results = cerebro.run()
    strat = results[0]

    # Collect analyzers
    sharpe = strat.analyzers.sharpe_a.get_analysis()
    dd = strat.analyzers.drawdown.get_analysis()
    rets_summary = strat.analyzers.returns.get_analysis()
    timeret = strat.analyzers.timereturn.get_analysis()

    sharpe_a = sharpe.get("sharperatio") if isinstance(sharpe, dict) else sharpe
    max_dd_pct = ((dd.get("max") or {}).get("drawdown") if isinstance(dd, dict) else None)

    # Build equity curve from per-bar returns
    ret_series = pd.Series(timeret) if isinstance(timeret, dict) else pd.Series(dtype=float)
    ret_series.index = pd.to_datetime(ret_series.index)
    equity = (1.0 + ret_series.fillna(0.0)).cumprod()

    # Normalized price (from adjusted Close) for plotting
    price = pd.to_numeric(df["Close"], errors="coerce")
    price_norm = price / price.iloc[0]

    # Align indices for plotting
    equity_aligned = equity.reindex(price.index).ffill()
    exposure_history = getattr(strat, "exposure_history", [])

    # Build daily_df from strategy records (realised exposure lives here)
    daily_df = None
    if getattr(strat, "daily_records", None):
        daily_df = pd.DataFrame(strat.daily_records)
        if not daily_df.empty and "date" in daily_df.columns:
            daily_df["date"] = pd.to_datetime(daily_df["date"])
            daily_df = daily_df.sort_values("date").set_index("date")
            if "exposure" in daily_df.columns:
                daily_df["exposure"] = pd.to_numeric(daily_df["exposure"], errors="coerce")

    os.makedirs(outdir, exist_ok=True)
    ts = nowstamp()
    png_path = os.path.join(outdir, f"trend_follow_{ticker}_{ts}.png")

    # Larger canvas for readability; higher DPI on save below
    # (User request: further increase resolution to avoid overlaps)
    fig, ax1 = plt.subplots(figsize=(34, 17))
    ax1.plot(price.index, price_norm, color="tab:blue", label=f"{ticker} (norm=1)")
    ax1.set_ylabel("Price (normalized)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(equity_aligned.index, equity_aligned, color="tab:orange", label="Equity")
    ax2.set_ylabel("Equity", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    # Exposure annotations: only show on *execution* (order completed) dates.
    # This matches "close exposure" after the rebalance/stop actually takes effect.
    exec_df = pd.DataFrame(getattr(strat, "debug_execs", []))
    if not exec_df.empty and "date" in exec_df.columns and "realised_exposure_after" in exec_df.columns:
        exec_df["date"] = pd.to_datetime(exec_df["date"])
        exec_df = exec_df.sort_values("date")
        exec_dates = exec_df["date"]
        exec_exposure = pd.to_numeric(exec_df["realised_exposure_after"], errors="coerce").fillna(0.0).astype(float).values
        equity_at_exec = equity_aligned.reindex(exec_dates, method="ffill")

        ax2.scatter(
            exec_dates,
            equity_at_exec.values,
            color="tab:orange",
            s=22,
            alpha=0.85,
            zorder=3,
            label="Exposure (realised)",
        )

        for i, (dt_i, eq_i, exp_i) in enumerate(zip(exec_dates, equity_at_exec.values, exec_exposure)):
            if pd.notna(eq_i):
                # Alternate offset to reduce overlap
                y = float(eq_i) * (1.012 if i % 2 == 0 else 0.988)
                va = "bottom" if i % 2 == 0 else "top"
                ax2.text(
                    dt_i,
                    y,
                    f"{float(exp_i):+.2f}",
                    fontsize=9,
                    color="tab:orange",
                    ha="left",
                    va=va,
                    rotation=25,
                )

        # --- Markers for trades (exec) ---
        # Derive position changes from executed events (post-fill)
        if "position_size_after" in exec_df.columns:
            exec_df["position_size_after"] = pd.to_numeric(exec_df["position_size_after"], errors="coerce").fillna(0.0)
            exec_df["pos_prev"] = exec_df["position_size_after"].shift(1).fillna(0.0)
            exec_df["pos_curr"] = exec_df["position_size_after"]

            # Map ATR stop trigger dates -> first subsequent exec that flattens position
            stop_exec_dates = set()
            reb_dbg = pd.DataFrame(getattr(strat, "debug_rebalances", []))
            rebalance_exec_dates = set()
            if not reb_dbg.empty and "date" in reb_dbg.columns and "event" in reb_dbg.columns:
                reb_dbg["date"] = pd.to_datetime(reb_dbg["date"])

                # ATR stops -> map to the exec day that flattens the position
                atr_stops = reb_dbg[reb_dbg["event"].astype(str).str.lower().eq("atr_stop")].sort_values("date")
                for stop_dt in atr_stops["date"].tolist():
                    cand = exec_df[(exec_df["date"] >= stop_dt) & (exec_df["pos_curr"] == 0.0)]
                    if not cand.empty:
                        stop_exec_dates.add(pd.Timestamp(cand["date"].iloc[0]).normalize())

                # Rebalance decisions -> map to likely execution dates (same day or next trading day)
                rb = reb_dbg[reb_dbg["event"].astype(str).str.lower().eq("rebalance")].sort_values("date")
                for rb_dt in rb["date"].tolist():
                    d0 = pd.Timestamp(rb_dt).normalize()
                    rebalance_exec_dates.add(d0)
                    rebalance_exec_dates.add((pd.Timestamp(rb_dt) + pd.tseries.offsets.BDay(1)).normalize())

            # helper to draw arrow + label
            def _arrow(dt, eq, direction, text, color, font_size=9):
                if not pd.notna(eq):
                    return
                y0 = float(eq)
                dy = float(eq) * 0.06
                if direction == "up":
                    xytext = (dt, y0 - dy)
                    xy = (dt, y0)
                else:
                    xytext = (dt, y0 + dy)
                    xy = (dt, y0)
                ax2.annotate(
                    text,
                    xy=xy,
                    xytext=xytext,
                    textcoords="data",
                    ha="center",
                    va="center",
                    fontsize=font_size,
                    color=color,
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
                    zorder=4,
                )

            def _dir_label(curr_pos: float) -> str:
                if curr_pos > 0:
                    return "LONG"
                if curr_pos < 0:
                    return "SHORT"
                return "FLAT"

            def _dir_color(curr_pos: float) -> str:
                if curr_pos > 0:
                    return "green"
                if curr_pos < 0:
                    return "red"
                return "black"

            def _dir_arrow(curr_pos: float) -> str:
                return "up" if curr_pos > 0 else "down"

            # draw markers for every EXEC trade (entry/adjust/flip/stop-exit)
            entry_id = 0
            current_entry_id = 0  # tracks the currently open position id (for STOP labels)

            for i, r in exec_df.reset_index(drop=True).iterrows():
                dt = pd.Timestamp(r["date"])
                eq = float(equity_aligned.reindex([dt], method="ffill").iloc[0])
                prev = float(r["pos_prev"])
                curr = float(r["pos_curr"])

                # stop exit (flat) - prefer stop classification over generic exit
                if curr == 0.0 and prev != 0.0 and dt.normalize() in stop_exec_dates:
                    _arrow(dt, eq, "down", f"STOP#{current_entry_id}", "black", font_size=10)
                    continue

                # Allocate a new position id on:
                # - entry from flat
                # - flip
                # - rebalance execution (treat each rebalance as a new "position instance")
                is_entry = (prev == 0.0 and curr != 0.0)
                is_flip = (prev > 0.0 and curr < 0.0) or (prev < 0.0 and curr > 0.0)
                is_rebalance_exec = (curr != 0.0 and dt.normalize() in rebalance_exec_dates)
                if is_entry or is_flip or is_rebalance_exec:
                    entry_id += 1
                    current_entry_id = entry_id

                # For every exec that results in a non-flat position (entry/adjust/flip), label the side
                if curr != 0.0:
                    # Alternate the arrow offset more aggressively to avoid overlaps
                    direction = _dir_arrow(curr_pos=curr)
                    label = f"{_dir_label(curr)}#{current_entry_id}"
                    color = _dir_color(curr)
                    _arrow(dt, eq, direction, label, color, font_size=9)
                    continue

    sharpe_str = f"{sharpe_a:.3f}" if sharpe_a is not None else "nan"
    maxdd_str = f"{max_dd_pct:.2f}" if max_dd_pct is not None else "nan"
    title = f"{ticker}  |  Sharpe_A={sharpe_str}, MaxDD%={maxdd_str}"
    ax1.set_title(title)

    # Combined legend
    lines, labels = [], []
    for ax in (ax1, ax2):
        lns, lbs = ax.get_legend_handles_labels()
        lines += lns
        labels += lbs
    if lines:
        ax1.legend(lines, labels, loc="best")

    plt.tight_layout()
    plt.savefig(png_path, dpi=450, bbox_inches="tight")
    plt.close(fig)

    # Export debug datasets (daily + events) to Excel
    if strat.daily_records and EXCEL_AVAILABLE:
        daily_df = pd.DataFrame(strat.daily_records)
        daily_df['date'] = pd.to_datetime(daily_df['date'])
        reb_df = pd.DataFrame(getattr(strat, "debug_rebalances", []))
        ord_df = pd.DataFrame(getattr(strat, "debug_orders", []))
        trd_df = pd.DataFrame(getattr(strat, "debug_trades", []))
        exe_df = pd.DataFrame(getattr(strat, "debug_execs", []))
        for _df in (reb_df, ord_df, trd_df):
            if not _df.empty and "date" in _df.columns:
                _df["date"] = pd.to_datetime(_df["date"])
        if not exe_df.empty and "date" in exe_df.columns:
            exe_df["date"] = pd.to_datetime(exe_df["date"])
        
        excel_path = png_path.replace('.png', '.xlsx')
        try:
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                daily_df.to_excel(writer, sheet_name='Daily Portfolio', index=False)
                if not reb_df.empty:
                    reb_df.to_excel(writer, sheet_name='Debug Rebalances', index=False)
                if not ord_df.empty:
                    ord_df.to_excel(writer, sheet_name='Debug Orders', index=False)
                if not trd_df.empty:
                    trd_df.to_excel(writer, sheet_name='Debug Trades', index=False)
                if not exe_df.empty:
                    exe_df.to_excel(writer, sheet_name='Debug Execs', index=False)
            print(f"Excel exported -> {excel_path}")
        except Exception as e:
            print(f"Failed to export Excel: {e}")
            # Fallback: export as CSV
            base = png_path.replace('.png', '')
            daily_df.to_csv(base + '_daily.csv', index=False)
            if not reb_df.empty:
                reb_df.to_csv(base + '_rebalances.csv', index=False)
            if not ord_df.empty:
                ord_df.to_csv(base + '_orders.csv', index=False)
            if not trd_df.empty:
                trd_df.to_csv(base + '_trades.csv', index=False)
            if not exe_df.empty:
                exe_df.to_csv(base + '_execs.csv', index=False)
            print(f"CSVs exported -> {base}_*.csv")
    
    # Calculate additional metrics for report
    annualized_return_pct = None
    total_return = None
    if isinstance(rets_summary, dict):
        annualized_return_pct = rets_summary.get('rnorm100')  # annualized return in percentage
        total_return = rets_summary.get('rtot')  # total return as decimal
    
    # Calculate Hit Ratio (percentage of winning trades)
    # Based on closed trades from notify_trade (pnlcomm > 0 = win)
    hit_ratio = None
    total_trades = 0
    winning_trades = 0
    if hasattr(strat, 'debug_trades') and strat.debug_trades:
        trades_df = pd.DataFrame(strat.debug_trades)
        # Filter valid trades with finite pnlcomm
        valid_trades = trades_df[pd.notna(trades_df['pnlcomm'])]
        if len(valid_trades) > 0:
            winning_trades = int((valid_trades['pnlcomm'] > 0).sum())
            total_trades = len(valid_trades)
            hit_ratio = float(winning_trades / total_trades)
    
    # Calculate Calmar Ratio (annualized return / max drawdown)
    calmar_ratio = None
    if annualized_return_pct is not None and max_dd_pct is not None and max_dd_pct != 0:
        calmar_ratio = (annualized_return_pct / 100.0) / (max_dd_pct / 100.0)
    
    # Build report
    report_lines = [
        "=" * 60,
        "=== Trend Follow Backtest Report ===",
        "=" * 60,
        "",
        f"Ticker:                 {ticker}",
        f"Date Range:             {start} -> {end or 'latest'}",
        f"Starting Cash:          ${cash:,.2f}",
        f"Commission:             {commission * 100:.2f}%",
        f"Short Selling:          {'Enabled' if shortcash else 'Disabled'}",
        "",
        "--- Strategy Parameters ---",
        f"Momentum Months:        {momentum_months}",
        f"EWMA CoM:               {ewma_com}",
        f"Holding Period Days:    {holding_period_days}",
        f"Exposure Cap (target):  {exposure_cap_used}x (clips target to ±{exposure_cap_used * 100:.0f}%)",
        f"Broker Leverage:        {broker_leverage_used}x (enables margin/borrowing)",
        f"Volatility Target:      {volatility_target * 100:.1f}%",
        f"Signal Long Threshold:  {signal_long_threshold:+.2f}",
        f"Signal Short Threshold: {signal_short_threshold:+.2f}",
        f"ATR Period:             {atr_period}",
        f"ATR Multiplier:         {atr_mult}",
        "",
        "--- Performance Metrics ---",
        f"Sharpe Ratio (ann.):    {f'{sharpe_a:.3f}' if sharpe_a is not None else 'N/A'}",
        f"Annualized Return:      {f'{annualized_return_pct:.2f}%' if annualized_return_pct is not None else 'N/A'}",
        f"Total Return:           {f'{total_return * 100:.2f}%' if total_return is not None else 'N/A'}",
        f"Hit Ratio (trades):     {f'{hit_ratio * 100:.2f}%' if hit_ratio is not None else 'N/A'}  ({winning_trades}/{total_trades} trades)",
        f"Max Drawdown:           {f'{max_dd_pct:.2f}%' if max_dd_pct is not None else 'N/A'}",
        f"Calmar Ratio:           {f'{calmar_ratio:.3f}' if calmar_ratio is not None else 'N/A'}",
        "",
        "--- Output Files ---",
        f"Chart:                  {png_path}",
    ]
    
    # Add Excel/CSV path if available
    if strat.daily_records and EXCEL_AVAILABLE:
        excel_path = png_path.replace('.png', '.xlsx')
        report_lines.append(f"Excel:                  {excel_path}")
    elif strat.daily_records:
        csv_path = png_path.replace('.png', '.csv')
        report_lines.append(f"CSV:                    {csv_path}")
    
    report_lines.extend([
        "",
        "=" * 60,
    ])
    
    # Print to console
    report_text = "\n".join(report_lines)
    print("\n" + report_text)
    
    # Save report to TXT file
    txt_path = png_path.replace('.png', '.txt')
    try:
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(report_text + "\n")
        print(f"Report saved -> {txt_path}")
    except Exception as e:
        print(f"Failed to save report: {e}")

    return png_path


def main():
    parser = argparse.ArgumentParser(description="Run single-asset trend-follow with vol targeting (no grid).")
    parser.add_argument("--ticker", type=str, default="AAPL")
    parser.add_argument("--start", type=str, default="2020-01-01")
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--cash", type=float, default=10000.0)
    parser.add_argument("--commission", type=float, default=0.001)
    parser.add_argument(
        "--leverage",
        type=float,
        default=None,
        help="Broker margin leverage (borrowing). If omitted, defaults to exposure_cap. Must be >= exposure_cap to allow target > 1 to execute.",
    )
    parser.add_argument("--shortcash", action="store_true", default=False)
    parser.add_argument("--interest", type=float, default=None)
    parser.add_argument("--interest_long", type=lambda x: str(x).lower() in {"true","1","yes"}, default=None)

    # Strategy params
    parser.add_argument("--momentum_months", type=int, default=6)
    parser.add_argument("--ewma_com", type=int, default=60)
    parser.add_argument("--holding_period_days", type=int, default=21)
    parser.add_argument("--exposure_cap", type=float, default=2.0, 
                        help="Max leverage cap: clips target exposure to [-cap, +cap]. E.g., 2.0 = max 200%% exposure")
    parser.add_argument("--volatility_target", type=float, default=0.20)
    parser.add_argument("--signal_long_threshold", type=float, default=0.00)
    parser.add_argument("--signal_short_threshold", type=float, default=-0.00)
    parser.add_argument("--atr_period", type=int, default=14)
    parser.add_argument("--atr_mult", type=float, default=3.0)
    parser.add_argument("--days_in_month", type=int, default=21)
    parser.add_argument("--days_in_year", type=int, default=261)
    parser.add_argument("--print_rebalance", action="store_true", default=False)
    parser.add_argument("--debug", action="store_true", default=False, help="Print per-rebalance/stop/exec debug lines")

    parser.add_argument("--outdir", type=str, default=os.path.join("outputs"))
    args = parser.parse_args()

    run_once(
        ticker=args.ticker,
        start=args.start,
        end=args.end,
        cash=args.cash,
        commission=args.commission,
        leverage=args.leverage,
        shortcash=bool(args.shortcash),
        interest=args.interest,
        interest_long=args.interest_long,
        momentum_months=args.momentum_months,
        ewma_com=args.ewma_com,
        holding_period_days=args.holding_period_days,
        exposure_cap=args.exposure_cap,
        volatility_target=args.volatility_target,
        signal_long_threshold=args.signal_long_threshold,
        signal_short_threshold=args.signal_short_threshold,
        atr_period=args.atr_period,
        atr_mult=args.atr_mult,
        days_in_month=args.days_in_month,
        days_in_year=args.days_in_year,
        print_rebalance=bool(args.print_rebalance),
        debug=bool(args.debug),
        outdir=args.outdir,
    )


if __name__ == "__main__":
    main()


