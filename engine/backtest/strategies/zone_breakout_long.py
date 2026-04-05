import math
from dataclasses import dataclass

import backtrader as bt
import numpy as np
import pandas as pd


# ========= 你需要从 openbb repo 抽出来/复用的函数 =========
# 建议直接搬到一个 shared module，例如:
#   zone_utils.py
#
# from zone_utils import (
#     resample_to_weekly,
#     build_composite_interval_volume_profile_zones,
#     build_avwap_features,
#     create_candidate_zones_from_avwap,
#     create_candidate_zones_from_vp,
#     merge_close_zones,
#     rank_zones_for_side,
# )
#
# 这里先用占位函数，避免示例太长。
def build_ranked_zones_from_history(df_hist: pd.DataFrame, params: dict) -> dict:
    """
    Return:
    {
        "support_zones": [ ... ranked zone dicts ... ],
        "resistance_zones": [ ... ranked zone dicts ... ],
    }
    """
    raise NotImplementedError("Move zone logic from app2.py / boundary_tester.zone_engine here.")


@dataclass
class EventDecision:
    should_enter: bool
    boundary_price: float | None
    chosen_zone: dict | None
    breakout_close: float | None


def evaluate_long_breakout_success(
    df: pd.DataFrame,
    idx: int,
    resistance_zones: list[dict],
    *,
    breakout_buffer_pct: float = 0.002,
    min_close_outside_zone: int = 2,
    lookahead_bars: int = 20,
    success_move_pct: float = 0.03,
    failure_reentry_bars: int = 5,
    failed_breakout_reentry_depth_frac: float = 0.25,
    failed_breakout_min_consecutive_inside_bars: int = 2,
    retest_buffer_pct: float = 0.002,
    hold_outside_bars_required: int = 2,
    require_retest_success: bool = False,
) -> EventDecision:
    """
    Long-only:
    only evaluate breakout_up on resistance zones.

    IMPORTANT:
    This uses future bars [idx+1, idx+lookahead_bars] to decide if the breakout
    is a "success" exactly like research labeling.
    So:
    - good for evaluating event quality / win-rate research
    - NOT causal for live trading
    """
    if idx < 1 or idx >= len(df):
        return EventDecision(False, None, None, None)

    row = df.iloc[idx]
    close = float(row["Close"])
    high = float(row["High"])
    low = float(row["Low"])

    best_zone = None
    best_score = -np.inf

    for zone in resistance_zones:
        boundary = float(zone["upper"])
        close_outside = close > boundary * (1.0 + breakout_buffer_pct)
        touched = high >= boundary

        if not (touched and close_outside):
            continue

        # need min_close_outside_zone consecutive closes outside
        start_idx = idx - min_close_outside_zone + 1
        if start_idx < 0:
            continue
        recent = df.iloc[start_idx: idx + 1]
        outside_mask = recent["Close"] > boundary * (1.0 + breakout_buffer_pct)
        if int(outside_mask.sum()) < min_close_outside_zone:
            continue

        # use future bars to label success
        future = df.iloc[idx + 1: idx + 1 + lookahead_bars].copy()
        if future.empty:
            continue

        breakout_close = close
        favorable_path = (future["High"] - breakout_close) / max(abs(breakout_close), 1e-9)
        target_hit_flag = bool((favorable_path >= success_move_pct).any())

        # hold outside
        outside_future = future["Close"] > boundary
        hold_outside_bars = 1
        for v in outside_future.tolist():
            if bool(v):
                hold_outside_bars += 1
            else:
                break
        hold_outside_flag = hold_outside_bars >= hold_outside_bars_required

        # fast fail / re-entry
        early_window = future.iloc[:failure_reentry_bars]
        zone_width = max(float(zone["upper"]) - float(zone["lower"]), 0.0)
        consecutive_inside = 0
        fast_fail_flag = False
        reentry_flag = False

        def detect_reentry(window_df: pd.DataFrame) -> bool:
            nonlocal consecutive_inside
            consecutive_inside = 0
            for _, r in window_df.iterrows():
                c = float(r["Close"])
                inside_boundary = c <= boundary
                deep_reentry = (
                    zone_width > 0 and
                    c <= float(zone["upper"]) - zone_width * failed_breakout_reentry_depth_frac
                )
                consecutive_inside = consecutive_inside + 1 if inside_boundary else 0
                if deep_reentry or consecutive_inside >= failed_breakout_min_consecutive_inside_bars:
                    return True
            return False

        fast_fail_flag = detect_reentry(early_window)
        reentry_flag = detect_reentry(future)

        # retest success
        retest_success_flag = False
        for pos, (_, r) in enumerate(future.iterrows()):
            bar_low = float(r["Low"])
            bar_close = float(r["Close"])
            if bar_low <= boundary * (1.0 + retest_buffer_pct) and bar_close > boundary:
                later = future.iloc[pos + 1:]
                if not later.empty and bool((later["High"] > float(r["High"])).any()):
                    retest_success_flag = True
                break

        success = (
            hold_outside_flag
            and (target_hit_flag or retest_success_flag)
            and ((not require_retest_success) or retest_success_flag)
            and (not fast_fail_flag)
        )

        if success:
            score = float(zone.get("institutional_score", 0.0))
            if score > best_score:
                best_score = score
                best_zone = zone

    if best_zone is None:
        return EventDecision(False, None, None, None)

    return EventDecision(
        should_enter=True,
        boundary_price=float(best_zone["upper"]),
        chosen_zone=best_zone,
        breakout_close=close,
    )


class ZoneBreakoutLong(bt.Strategy):
    params = dict(
        zone_lookback_bars=260,
        cash_buffer=0.98,

        # app2 / zone-engine style params
        vp_bins=48,
        weekly_vp_lookback=8,
        weekly_vp_bins=24,
        zone_expand_pct=0.005,
        hv_node_quantile=0.75,
        merge_pct=0.006,
        max_support_zones=3,
        max_resistance_zones=3,
        reaction_lookahead=5,
        reaction_return_threshold=0.015,
        min_touch_gap=3,

        # boundary tester style params
        breakout_buffer_pct=0.002,
        min_close_outside_zone=2,
        lookahead_bars=20,
        success_move_pct=0.03,
        failure_reentry_bars=5,
        failed_breakout_reentry_depth_frac=0.25,
        failed_breakout_min_consecutive_inside_bars=2,
        retest_buffer_pct=0.002,
        hold_outside_bars_required=2,
        require_retest_success=False,

        # risk
        initial_stop_pct=0.03,
        atr_period=10,      # ~2 weeks
        atr_multiple=3.0,
    )

    def __init__(self):
        self.atr = bt.indicators.ATR(self.data, period=self.p.atr_period)
        self.order = None
        self.entry_price = None
        self.stop_price = None
        self.trade_log = []

    def log_trade(self, msg):
        dt = self.datas[0].datetime.date(0)
        print(f"{dt} | {msg}")

    def next(self):
        if len(self.data) < max(self.p.zone_lookback_bars, self.p.atr_period + 2):
            return

        if self.order:
            return

        close = float(self.data.close[0])

        # ===== exit logic: close-only stop =====
        if self.position:
            atr_stop = close - self.p.atr_multiple * float(self.atr[0])
            self.stop_price = max(self.stop_price or -math.inf, atr_stop)

            if close <= self.stop_price:
                self.order = self.close()
                self.log_trade(
                    f"EXIT close-stop close={close:.2f}, stop={self.stop_price:.2f}"
                )
            return

        # ===== build history df =====
        hist_len = min(len(self.data), self.p.zone_lookback_bars)
        rows = []
        for i in range(-hist_len + 1, 1):
            rows.append({
                "Date": bt.num2date(self.data.datetime[i]),
                "Open": float(self.data.open[i]),
                "High": float(self.data.high[i]),
                "Low": float(self.data.low[i]),
                "Close": float(self.data.close[i]),
                "Volume": float(self.data.volume[i]),
            })
        df_hist = pd.DataFrame(rows)

        zone_pack = build_ranked_zones_from_history(
            df_hist=df_hist,
            params=dict(
                vp_bins=self.p.vp_bins,
                weekly_vp_lookback=self.p.weekly_vp_lookback,
                weekly_vp_bins=self.p.weekly_vp_bins,
                zone_expand_pct=self.p.zone_expand_pct,
                hv_node_quantile=self.p.hv_node_quantile,
                merge_pct=self.p.merge_pct,
                max_support_zones=self.p.max_support_zones,
                max_resistance_zones=self.p.max_resistance_zones,
                reaction_lookahead=self.p.reaction_lookahead,
                reaction_return_threshold=self.p.reaction_return_threshold,
                min_touch_gap=self.p.min_touch_gap,
            ),
        )

        decision = evaluate_long_breakout_success(
            df=df_hist,
            idx=len(df_hist) - 1,
            resistance_zones=zone_pack["resistance_zones"],
            breakout_buffer_pct=self.p.breakout_buffer_pct,
            min_close_outside_zone=self.p.min_close_outside_zone,
            lookahead_bars=self.p.lookahead_bars,
            success_move_pct=self.p.success_move_pct,
            failure_reentry_bars=self.p.failure_reentry_bars,
            failed_breakout_reentry_depth_frac=self.p.failed_breakout_reentry_depth_frac,
            failed_breakout_min_consecutive_inside_bars=self.p.failed_breakout_min_consecutive_inside_bars,
            retest_buffer_pct=self.p.retest_buffer_pct,
            hold_outside_bars_required=self.p.hold_outside_bars_required,
            require_retest_success=self.p.require_retest_success,
        )

        if decision.should_enter:
            cash = self.broker.getcash()
            size = int((cash * self.p.cash_buffer) / close)
            if size > 0:
                self.entry_price = close
                self.stop_price = close * (1.0 - self.p.initial_stop_pct)
                self.order = self.buy(size=size)
                self.log_trade(
                    f"BUY close={close:.2f}, size={size}, init_stop={self.stop_price:.2f}"
                )

    def notify_order(self, order):
        if order.status in [order.Completed, order.Canceled, order.Margin, order.Rejected]:
            self.order = None

    def notify_trade(self, trade):
        if trade.isclosed:
            self.trade_log.append({
                "date": self.datas[0].datetime.date(0),
                "pnl": trade.pnlcomm,
                "pnl_pct_est": (trade.pnlcomm / max(self.broker.startingcash, 1e-9)),
            })
            self.entry_price = None
            self.stop_price = None