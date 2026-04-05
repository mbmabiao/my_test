#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run backtest for ZoneBreakoutLong strategy on a single stock.

Example:
    python run_zone_breakout_long.py --ticker AAPL --start 2020-01-01 --end 2025-12-31

Optional:
    python run_zone_breakout_long.py --ticker NVDA --cash 100000 --commission 0.001 --plot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

# -------------------------------------------------------------------
# Make project root importable
# Adjust this if your script is stored elsewhere
# -------------------------------------------------------------------
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# If this runner sits under engine/backtest/, change to:
# PROJECT_ROOT = CURRENT_FILE.parents[2]

from engine.backtest.bt_runner import run_backtest, pretty_print_result
from engine.backtest.strategies.zone_breakout_long import ZoneBreakoutLong


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ZoneBreakoutLong backtest on a single stock."
    )

    parser.add_argument("--ticker", type=str, required=True, help="Ticker symbol, e.g. AAPL")
    parser.add_argument("--start", type=str, default="2020-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD")
    parser.add_argument("--cash", type=float, default=100000.0, help="Initial cash")
    parser.add_argument("--commission", type=float, default=0.001, help="Commission rate")
    parser.add_argument("--plot", action="store_true", help="Show plot")
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save result JSON, e.g. outputs/aapl_result.json",
    )

    # strategy params
    parser.add_argument("--zone-lookback-bars", type=int, default=260)
    parser.add_argument("--cash-buffer", type=float, default=0.98)

    parser.add_argument("--vp-bins", type=int, default=48)
    parser.add_argument("--weekly-vp-lookback", type=int, default=8)
    parser.add_argument("--weekly-vp-bins", type=int, default=24)
    parser.add_argument("--zone-expand-pct", type=float, default=0.005)
    parser.add_argument("--hv-node-quantile", type=float, default=0.75)
    parser.add_argument("--merge-pct", type=float, default=0.006)

    parser.add_argument("--max-support-zones", type=int, default=3)
    parser.add_argument("--max-resistance-zones", type=int, default=3)
    parser.add_argument("--reaction-lookahead", type=int, default=5)
    parser.add_argument("--reaction-return-threshold", type=float, default=0.015)
    parser.add_argument("--min-touch-gap", type=int, default=3)

    parser.add_argument("--breakout-buffer-pct", type=float, default=0.002)
    parser.add_argument("--min-close-outside-zone", type=int, default=2)
    parser.add_argument("--lookahead-bars", type=int, default=20)
    parser.add_argument("--success-move-pct", type=float, default=0.03)
    parser.add_argument("--failure-reentry-bars", type=int, default=5)
    parser.add_argument("--failed-breakout-reentry-depth-frac", type=float, default=0.25)
    parser.add_argument("--failed-breakout-min-consecutive-inside-bars", type=int, default=2)
    parser.add_argument("--retest-buffer-pct", type=float, default=0.002)
    parser.add_argument("--hold-outside-bars-required", type=int, default=2)
    parser.add_argument("--require-retest-success", action="store_true")

    parser.add_argument("--initial-stop-pct", type=float, default=0.03)
    parser.add_argument("--atr-period", type=int, default=10)
    parser.add_argument("--atr-multiple", type=float, default=3.0)

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    try:
        datetime.strptime(args.start, "%Y-%m-%d")
        if args.end is not None:
            datetime.strptime(args.end, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("start/end must be in YYYY-MM-DD format") from exc

    if not (0 < args.cash_buffer <= 1):
        raise ValueError("--cash-buffer must be in (0, 1]")

    if args.cash <= 0:
        raise ValueError("--cash must be > 0")

    if args.atr_period <= 0:
        raise ValueError("--atr-period must be > 0")

    if args.atr_multiple <= 0:
        raise ValueError("--atr-multiple must be > 0")

    if args.initial_stop_pct <= 0:
        raise ValueError("--initial-stop-pct must be > 0")


def build_strategy_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "zone_lookback_bars": args.zone_lookback_bars,
        "cash_buffer": args.cash_buffer,
        "vp_bins": args.vp_bins,
        "weekly_vp_lookback": args.weekly_vp_lookback,
        "weekly_vp_bins": args.weekly_vp_bins,
        "zone_expand_pct": args.zone_expand_pct,
        "hv_node_quantile": args.hv_node_quantile,
        "merge_pct": args.merge_pct,
        "max_support_zones": args.max_support_zones,
        "max_resistance_zones": args.max_resistance_zones,
        "reaction_lookahead": args.reaction_lookahead,
        "reaction_return_threshold": args.reaction_return_threshold,
        "min_touch_gap": args.min_touch_gap,
        "breakout_buffer_pct": args.breakout_buffer_pct,
        "min_close_outside_zone": args.min_close_outside_zone,
        "lookahead_bars": args.lookahead_bars,
        "success_move_pct": args.success_move_pct,
        "failure_reentry_bars": args.failure_reentry_bars,
        "failed_breakout_reentry_depth_frac": args.failed_breakout_reentry_depth_frac,
        "failed_breakout_min_consecutive_inside_bars": args.failed_breakout_min_consecutive_inside_bars,
        "retest_buffer_pct": args.retest_buffer_pct,
        "hold_outside_bars_required": args.hold_outside_bars_required,
        "require_retest_success": args.require_retest_success,
        "initial_stop_pct": args.initial_stop_pct,
        "atr_period": args.atr_period,
        "atr_multiple": args.atr_multiple,
    }


def enrich_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Add extra summary fields that bt_runner may not expose directly.
    """
    out = dict(result)

    wins = out.get("wins", 0) or 0
    losses = out.get("losses", 0) or 0
    trades_closed = out.get("trades_closed", 0) or 0

    if trades_closed <= 0:
        out["win_rate_pct"] = 0.0
    else:
        out["win_rate_pct"] = round(100.0 * wins / trades_closed, 4)

    # bt_runner often exposes:
    # rtot   -> total return in decimal
    # rnorm100 -> annualised return in %
    if out.get("rtot") is not None:
        out["total_return_pct"] = round(float(out["rtot"]) * 100.0, 4)
    elif out.get("final_value") is not None and out.get("start_cash") is not None:
        start_cash = float(out["start_cash"])
        final_value = float(out["final_value"])
        out["total_return_pct"] = round((final_value / start_cash - 1.0) * 100.0, 4)
    else:
        out["total_return_pct"] = None

    if out.get("rnorm100") is not None:
        out["annual_return_pct"] = round(float(out["rnorm100"]), 4)
    else:
        out["annual_return_pct"] = None

    return out


def print_summary(result: Dict[str, Any], ticker: str) -> None:
    print("\n" + "=" * 80)
    print(f"ZoneBreakoutLong summary for {ticker}")
    print("=" * 80)

    print(f"Trades closed      : {result.get('trades_closed')}")
    print(f"Wins               : {result.get('wins')}")
    print(f"Losses             : {result.get('losses')}")
    print(f"Win rate (%)       : {result.get('win_rate_pct')}")
    print(f"Sharpe             : {result.get('sharpe_a')}")
    print(f"Annual return (%)  : {result.get('annual_return_pct')}")
    print(f"Total return (%)   : {result.get('total_return_pct')}")
    print(f"Max drawdown (%)   : {result.get('max_dd_pct')}")
    print(f"Final value        : {result.get('final_value')}")
    print("=" * 80 + "\n")


def save_json(result: Dict[str, Any], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    print(f"Saved JSON to: {path}")


def main() -> None:
    args = parse_args()
    validate_args(args)

    strategy_kwargs = build_strategy_kwargs(args)

    result = run_backtest(
        data_or_tickers=[args.ticker],
        strategy_cls=ZoneBreakoutLong,
        start=args.start,
        end=args.end,
        cash=args.cash,
        commission=args.commission,
        sizer="none",
        use_coc=True,
        plot=args.plot,
        **strategy_kwargs,
    )

    result = enrich_result(result)

    # keep original pretty output if your bt_runner has it
    try:
        pretty_print_result(result)
    except Exception:
        pass

    print_summary(result, args.ticker)

    if args.output_json:
        result["ticker"] = args.ticker
        result["start"] = args.start
        result["end"] = args.end
        result["strategy"] = "ZoneBreakoutLong"
        result["strategy_kwargs"] = strategy_kwargs
        save_json(result, args.output_json)


if __name__ == "__main__":
    main()