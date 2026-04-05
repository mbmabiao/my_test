import math
from typing import Any, Dict, Optional

import backtrader as bt
import numpy as np


class TrendVolTarget21D(bt.Strategy):
    """
    Single-asset trend following with volatility targeting (EWMA),
    rebalanced every fixed number of trading days (e.g. 21).

    Core idea
    ---------
    1) Trend / direction (signal):
       - Compute cumulative LOG returns over multiple horizons (1m/3m/12m),
         then do equal-weight voting:
           vote_h = +1 if cumret_h > long_threshold
                   -1 if cumret_h < short_threshold
                    0 otherwise
         sign = sign(sum(votes)). If sum == 0 => flat.
       - IMPORTANT: to avoid look-ahead, the signal uses returns up to t-1 (yesterday),
         NOT including today's return on bar t.

    2) Risk / volatility estimate:
       - EWMA variance on daily LOG returns:
           var_t = lam * var_{t-1} + (1 - lam) * r_{t-1}^2
       - IMPORTANT: update uses r_{t-1}^2, not r_t^2, to avoid look-ahead.

    3) Position sizing (vol targeting):
       - Annualised sigma:
           sigma_ann = sqrt(days_in_year * var_daily)
       - Target exposure (portfolio percent) for this single asset:
           target = sign * (target_vol_ann / sigma_ann)
       - Clip to [-exposure_cap, +exposure_cap].

    4) Rebalance: 
       - Every holding_period_days bars (default 21). This is your "monthly-ish" schedule.

    5) ATR stop:
       - If in a position, exit when price crosses the ATR-based stop.

    Notes on Backtrader execution
    -----------------------------
    - By default, Backtrader executes market orders on the *next* bar.
      This means: you compute signal/vol at bar t close, and the order is filled at bar t+1 open.
      Our no-look-ahead logic (using up to t-1 data) is conservative and consistent.
    - If you enable cheat-on-close elsewhere, revisit the alignment (not done here).
    """

    params = dict(
        # --- Trend signal lookback / voting horizons ---
        # Equal-weight votes across these horizons using cumulative log returns.
        momentum_horizons_months=(1, 3, 12),
        days_in_month=21,          # 21 -> 12*21=252 trading days lookback

        # --- Signal thresholds ---
        signal_long_threshold=0.0,   # cumret must be > this to go long
        signal_short_threshold=0.0,  # cumret must be < this to go short

        # --- EWMA volatility ---
        ewma_com=60,               # Center-of-Mass; lam = com/(1+com). Larger com => slower response.
        days_in_year=261,          # annualisation factor for daily variance -> annual sigma

        # --- Rebalance & risk targets ---
        holding_period_days=21,    # rebalance every 21 trading days
        volatility_target=0.40,    # annualised target volatility, e.g. 40% => 0.40
        exposure_cap=10.0,         # max absolute exposure/leverage (1.0 = no leverage)

        # --- ATR stop ---
        atr_period=14,             # ATR lookback period
        atr_mult=3.0,              # stop distance in ATR multiples

        # --- Safety / numerics ---
        min_bars=5,                # minimum bars before doing anything
        sigma_floor=1e-8,          # avoid blow-ups if sigma is tiny
        print_rebalance=False,     # print debug per rebalance
        debug=False,               # if True, print per-rebalance/stop/exec debug lines
    )

    def __init__(self):
        # EWMA daily variance state (var on daily log returns, NOT annualised)
        self._ewma_var_daily: Optional[float] = None

        # Store last computed daily log return r_t so next bar we can update EWMA with r_{t-1}^2
        self._last_return: Optional[float] = None

        # Rebalance scheduler counter
        self._bars_since_rebalance: int = 0
 
        # Cache latest target (useful for analyzers/plotting)
        self.current_target_exposure: Optional[float] = None
        self.current_signal: Optional[int] = None
        self.current_sigma_ann: Optional[float] = None
        self.exposure_history = []
        
        # Daily portfolio tracking for Excel export
        self.daily_records = []
        # Debug datasets (exported by runner)
        self.debug_rebalances = []
        self.debug_orders = []
        self.debug_trades = []
        self.debug_execs = []

        # Position instance numbering for debugging/plotting conversations
        # - Increment on every rebalance execution that results in a non-flat position (even if same direction)
        # - STOP keeps the id of the position being closed
        self._position_seq: int = 0
        self._current_position_id: int = 0

        # Track why each order was created (rebalance vs stop) by order.ref
        self._order_meta: Dict[int, Dict[str, Any]] = {}

        # Convert COM to EWMA decay parameter (Backtrader doesn't enforce a standard; we define it)
        # Common pandas relationship: alpha = 1/(1+com), so lam = 1-alpha = com/(1+com)
        com = float(self.p.ewma_com)
        self._lam = com / (1.0 + com) if com >= 0 else 0.0 

        # ATR indicator for stop loss
        self.atr = bt.indicators.ATR(self.data, period=int(self.p.atr_period))

        # ATR trailing stop state (updated from actual filled position)
        self._pos_size_prev: float = 0.0
        self._highest_since_entry: Optional[float] = None
        self._lowest_since_entry: Optional[float] = None

    def _update_trailing_extremes(self, position_size: float, price: float) -> None:
        """
        Maintain highest/lowest since entry for trailing ATR stops.

        - Long: track highest close since entry
        - Short: track lowest close since entry
        Reset when position is closed or flipped.
        """
        prev = float(self._pos_size_prev)
        curr = float(position_size)

        # Flat -> reset
        if curr == 0.0:
            self._highest_since_entry = None
            self._lowest_since_entry = None
            self._pos_size_prev = 0.0
            return

        # New position opened or flipped direction -> reset extremes to current price
        if (prev == 0.0 and curr != 0.0) or (prev > 0.0 and curr < 0.0) or (prev < 0.0 and curr > 0.0):
            if curr > 0.0:
                self._highest_since_entry = float(price)
                self._lowest_since_entry = None
            else:
                self._lowest_since_entry = float(price)
                self._highest_since_entry = None
            self._pos_size_prev = curr
            return

        # Same direction -> update extremes
        if curr > 0.0:
            if self._highest_since_entry is None:
                self._highest_since_entry = float(price)
            else:
                self._highest_since_entry = float(max(self._highest_since_entry, price))
        else:
            if self._lowest_since_entry is None:
                self._lowest_since_entry = float(price)
            else:
                self._lowest_since_entry = float(min(self._lowest_since_entry, price))

        self._pos_size_prev = curr

    def notify_order(self, order):
        # Record order lifecycle for debugging fills/rejections
        dt = self.data.datetime.date(0)
        status = order.getstatusname()
        created_price = getattr(order.created, "price", None)
        created_size = getattr(order.created, "size", None)
        executed_price = getattr(order.executed, "price", None)
        executed_size = getattr(order.executed, "size", None)
        executed_value = getattr(order.executed, "value", None)
        executed_comm = getattr(order.executed, "comm", None)

        ref = int(getattr(order, "ref", -1))
        meta = self._order_meta.get(ref, {})

        self.debug_orders.append(
            {
                "date": dt,
                "ref": ref,
                "status": status,
                "isbuy": bool(order.isbuy()),
                "issell": bool(order.issell()),
                "created_price": created_price,
                "created_size": created_size,
                "executed_price": executed_price,
                "executed_size": executed_size,
                "executed_value": executed_value,
                "executed_comm": executed_comm,
                "cash": float(self.broker.getcash()),
                "total_value": float(self.broker.getvalue()),
                "reason": meta.get("reason"),
                "position_id_before": meta.get("position_id_before"),
                "stop_position_id": meta.get("stop_position_id"),
            }
        )

        # Record execution-point realised exposure (post-fill) for plotting/diagnostics
        if status == "Completed":
            price = float(self.data.close[0])
            pos_size = float(self.getposition(self.data).size)
            value = float(self.broker.getvalue())
            pos_value = pos_size * price
            realised_exposure = (pos_value / value) if value > 0 else 0.0

            # Determine label/id for this execution
            reason = meta.get("reason")
            label = None
            position_id = self._current_position_id
            closed_position_id = None

            if reason == "atr_stop":
                closed_position_id = int(meta.get("stop_position_id") or self._current_position_id or 0)
                label = f"STOP#{closed_position_id}" if closed_position_id else "STOP"
                self._current_position_id = 0
                position_id = 0
            elif reason == "rebalance":
                # Treat each rebalance execution as a new position instance (even if direction unchanged)
                if pos_size != 0.0:
                    self._position_seq += 1
                    self._current_position_id = self._position_seq
                    position_id = self._current_position_id
                    label = f"{'LONG' if pos_size > 0 else 'SHORT'}#{position_id}"
                else:
                    # Rebalance to flat
                    closed_position_id = int(meta.get("position_id_before") or self._current_position_id or 0)
                    label = f"FLAT#{closed_position_id}" if closed_position_id else "FLAT"
                    self._current_position_id = 0
                    position_id = 0

            self.debug_execs.append(
                {
                    "date": dt,
                    "ref": ref,
                    "isbuy": bool(order.isbuy()),
                    "issell": bool(order.issell()),
                    "fill_price": executed_price,
                    "fill_size": executed_size,
                    "position_size_after": pos_size,
                    "cash_after": float(self.broker.getcash()),
                    "total_value_after": value,
                    "realised_exposure_after": realised_exposure,
                    "target_exposure": self.current_target_exposure,
                    "signal": self.current_signal,
                    "reason": reason,
                    "position_id": position_id,
                    "closed_position_id": closed_position_id,
                    "label": label,
                }
            )

            if bool(self.p.debug) and label:
                if "STOP" in label:
                    emoji = "🛑"
                elif "LONG" in label:
                    emoji = "🟢"
                elif "SHORT" in label:
                    emoji = "🔴"
                else:
                    emoji = "⚪"
                
                print(
                    f"\n  {emoji} [{dt}] EXECUTION: {label}\n"
                    f"    Reason:          {reason}\n"
                    f"    Fill:            {executed_size} shares @ ${executed_price:.2f}\n"
                    f"    Position After:  {pos_size:.0f} shares\n"
                    f"    Exposure After:  {realised_exposure:+.4f}x\n"
                    f"    Cash:            ${float(self.broker.getcash()):,.2f}\n"
                    f"    Total Value:     ${value:,.2f}\n"
                    f"    {'─'*50}"
                )

            # Remove meta once order is completed
            if ref in self._order_meta:
                self._order_meta.pop(ref, None)

    def notify_trade(self, trade):
        # Record trade closes for debugging PnL attribution
        if not trade.isclosed:
            return
        dt = self.data.datetime.date(0)
        pnl = float(getattr(trade, "pnl", float("nan")))
        pnlcomm = float(getattr(trade, "pnlcomm", float("nan")))
        self.debug_trades.append(
            {
                "date": dt,
                "pnl": pnl,
                "pnlcomm": pnlcomm,
                "size": float(getattr(trade, "size", float("nan"))),
                "price": float(getattr(trade, "price", float("nan"))),
                "value": float(getattr(trade, "value", float("nan"))),
            }
        )
        if bool(self.p.debug):
            emoji = "💰" if pnlcomm >= 0 else "📉"
            print(
                f"\n  {emoji} [{dt}] TRADE CLOSED\n"
                f"    PnL (gross):     ${pnl:,.2f}\n"
                f"    PnL (net):       ${pnlcomm:,.2f}\n"
                f"    {'─'*50}"
            )

    # ---------- Helper: compute today's log return r_t ----------
    def _calc_log_return(self, c0: float, c1: float) -> float:
        """
        Compute log return from previous close c1 to current close c0:
            r_t = log(c0 / c1)
        """
        return math.log(c0 / c1)

    # ---------- Helper: update EWMA variance using r_{t-1}^2 ----------
    def _update_ewma_var_daily(self, r_prev_sq: float) -> None:
        """
        EWMA daily variance update:
            var_t = lam * var_{t-1} + (1-lam) * r_{t-1}^2

        We feed r_{t-1}^2 to avoid look-ahead.
        """
        lam = self._lam
        if self._ewma_var_daily is None:
            # Seed with the first available squared return
            self._ewma_var_daily = float(r_prev_sq)
        else:
            self._ewma_var_daily = float(lam * self._ewma_var_daily + (1.0 - lam) * r_prev_sq)

    # ---------- Helper: get cumulative log return for momentum (for Excel export) ----------
    def _get_momentum_cumret_for_months(self, months: int) -> Optional[float]:
        """
        Compute cumulative log return over the lookback window (same as used for signal).
        
        Returns the cumulative return value (not just sign), for Excel debugging.
        Returns None if insufficient data.
        """
        lookback_days = int(months) * int(self.p.days_in_month)
        if lookback_days <= 0:
            return 0.0

        # Need (lookback_days + 2) closes to get (lookback_days + 1) returns,
        # then drop the most recent return (which would include today's close) to avoid look-ahead.
        needed_closes = lookback_days + 2
        if len(self.data) < max(int(self.p.min_bars), needed_closes):
            return None

        closes = np.asarray(self.data.close.get(size=needed_closes), dtype=float)
        if closes.size < needed_closes or np.any(closes <= 0) or not np.isfinite(closes).all():
            return None

        # Log returns for each day in the window, length = lookback_days + 1
        rets = np.log(closes[1:] / closes[:-1])

        # Exclude the most recent return (t-1 -> t) to avoid look-ahead.
        # Remaining length should be exactly lookback_days.
        rets_past = rets[:-1]
        if rets_past.size != lookback_days:
            return None
        if rets_past.size == 0 or not np.isfinite(rets_past).all():
            return None

        return float(np.sum(rets_past))

    # ---------- Helper: multi-horizon equal-weight voting signal ----------
    def _momentum_signal(self):
        """
        Returns a dict for debugging:
          - cumrets: dict[str, Optional[float]] (keys '1m','3m','12m', ...)
          - votes: dict[str, Optional[int]]
          - vote_sum: Optional[int]
          - vote_avg: Optional[float]
          - signal: Optional[int]
        """
        horizons = list(getattr(self.p, "momentum_horizons_months", (1, 3, 12)))
        cumrets = {}
        votes = {}

        long_thresh = float(self.p.signal_long_threshold)
        short_thresh = float(self.p.signal_short_threshold)

        for m in horizons:
            key = f"{int(m)}m"
            cr = self._get_momentum_cumret_for_months(int(m))
            cumrets[key] = cr
            if cr is None:
                votes[key] = None
            elif cr > long_thresh:
                votes[key] = 1
            elif cr < short_thresh:
                votes[key] = -1
            else:
                votes[key] = 0

        # Require all horizons available
        if any(v is None for v in votes.values()):
            return dict(horizons=horizons, cumrets=cumrets, votes=votes, vote_sum=None, vote_avg=None, signal=None, n_votes=0)

        vote_sum = int(sum(int(v) for v in votes.values()))
        n_votes = len(votes)
        vote_avg = float(vote_sum) / float(n_votes) if n_votes > 0 else None
        signal = 1 if vote_sum > 0 else (-1 if vote_sum < 0 else 0)
        return dict(
            horizons=horizons,
            cumrets=cumrets,
            votes=votes,
            vote_sum=vote_sum,
            vote_avg=vote_avg,
            signal=signal,
            n_votes=n_votes,
        )

    def _momentum_sign(self) -> Optional[int]:
        info = self._momentum_signal()
        return info["signal"]

    def next(self):
        """
        Called on each bar.

        We do three phases:
          A) compute today's return r_t and update EWMA using r_{t-1}^2 (if available)
          B) schedule: only rebalance every holding_period_days
          C) on rebalance: compute signal, sigma, and set target exposure
        """
        dt = self.data.datetime.date(0)
        price = float(self.data.close[0])
        cash = float(self.broker.getcash())
        value = float(self.broker.getvalue())
        position_size = float(self.getposition(self.data).size)
        position_value = position_size * price

        # Update trailing extremes using current (already-filled) position
        self._update_trailing_extremes(position_size=position_size, price=price)
        
        # Initialize daily record with basic info
        daily_record = {
            'date': dt,
            'price': price,
            'position_size': position_size,
            'position_value': position_value,
            'cash': cash,
            'total_value': value,
            'exposure': position_value / value if value > 0 else 0.0,
            'target_exposure': self.current_target_exposure,
            'pnl': value - float(self.broker.startingcash),
        }
        
        # Need at least 2 bars to compute a return
        if len(self.data) < 2:
            # Fill with NaN for first bar
            daily_record.update({
                'return': None,
                'log_return': None,
                'ewma_var_daily': None,
                'ewma_sigma_ann': None,
                'momentum_cumret': None,
                'signal': None,
                'atr': None,
                'atr_stop_price': None,
                'atr_stop_triggered': None,
                'highest_since_entry': self._highest_since_entry,
                'lowest_since_entry': self._lowest_since_entry,
            })
            self.daily_records.append(daily_record)
            return

        c0 = float(self.data.close[0])   # today's close
        c1 = float(self.data.close[-1])  # yesterday's close
        if c0 <= 0 or c1 <= 0:
            daily_record.update({
                'return': None,
                'log_return': None,
                'ewma_var_daily': self._ewma_var_daily,
                'ewma_sigma_ann': None,
                'momentum_cumret': None,
                'signal': self.current_signal,
                'atr': None,
                'atr_stop_price': None,
                'atr_stop_triggered': None,
                'highest_since_entry': self._highest_since_entry,
                'lowest_since_entry': self._lowest_since_entry,
            })
            self.daily_records.append(daily_record)
            return

        # A) compute today's log return r_t (based on close-to-close)
        r_t = self._calc_log_return(c0=c0, c1=c1)
        simple_return = (c0 / c1) - 1.0

        # Update EWMA variance using r_{t-1}^2 (no look-ahead)
        if self._last_return is not None and np.isfinite(self._last_return):
            self._update_ewma_var_daily(r_prev_sq=float(self._last_return ** 2))

        # Compute annualized sigma from current EWMA variance
        sigma_ann = None
        if self._ewma_var_daily is not None and np.isfinite(self._ewma_var_daily) and self._ewma_var_daily > 0:
            sigma_ann = math.sqrt(float(self.p.days_in_year) * float(self._ewma_var_daily))
            sigma_ann = max(sigma_ann, float(self.p.sigma_floor))

        # Multi-horizon momentum signal details for this bar (for Excel/debug)
        mh = self._momentum_signal()
        momentum_cumret_12m = mh["cumrets"].get("12m") if isinstance(mh, dict) else None

        # ATR trailing stop calculation (highest/lowest since entry)
        atr_value = float(self.atr[0]) if np.isfinite(self.atr[0]) else None
        atr_stop_price = None
        atr_stop_triggered = False
        if atr_value is not None and np.isfinite(atr_value):
            if position_size > 0 and self._highest_since_entry is not None:
                atr_stop_price = float(self._highest_since_entry) - float(self.p.atr_mult) * float(atr_value)
                if c0 <= atr_stop_price:
                    atr_stop_triggered = True
            elif position_size < 0 and self._lowest_since_entry is not None:
                atr_stop_price = float(self._lowest_since_entry) + float(self.p.atr_mult) * float(atr_value)
                if c0 >= atr_stop_price:
                    atr_stop_triggered = True

        # Update daily record with calculated values
        daily_record.update({
            'return': simple_return,
            'log_return': r_t,
            'ewma_var_daily': self._ewma_var_daily,
            'ewma_sigma_ann': sigma_ann,
            'momentum_cumret': momentum_cumret_12m,
            'signal_calc': mh.get("signal") if isinstance(mh, dict) else None,
            'signal_vote_sum': mh.get("vote_sum") if isinstance(mh, dict) else None,
            'signal_n_votes': mh.get("n_votes") if isinstance(mh, dict) else None,
            'signal_vote_avg': mh.get("vote_avg") if isinstance(mh, dict) else None,
            'cumret_1m': (mh.get("cumrets") or {}).get("1m") if isinstance(mh, dict) else None,
            'cumret_3m': (mh.get("cumrets") or {}).get("3m") if isinstance(mh, dict) else None,
            'cumret_12m': (mh.get("cumrets") or {}).get("12m") if isinstance(mh, dict) else None,
            'vote_1m': (mh.get("votes") or {}).get("1m") if isinstance(mh, dict) else None,
            'vote_3m': (mh.get("votes") or {}).get("3m") if isinstance(mh, dict) else None,
            'vote_12m': (mh.get("votes") or {}).get("12m") if isinstance(mh, dict) else None,
            'signal': self.current_signal,
            'atr': atr_value,
            'atr_stop_price': atr_stop_price,
            'atr_stop_triggered': atr_stop_triggered,
            'highest_since_entry': self._highest_since_entry,
            'lowest_since_entry': self._lowest_since_entry,
        })
        self.daily_records.append(daily_record)

        # ATR stop: exit position and reset target to 0
        # Strategy will re-evaluate on next rebalance day
        if atr_stop_triggered:
            stop_order = self.close()
            if stop_order is not None:
                try:
                    self._order_meta[int(stop_order.ref)] = {
                        "reason": "atr_stop",
                        "stop_position_id": int(self._current_position_id),
                        "position_id_before": int(self._current_position_id),
                    }
                except Exception:
                    pass
            self.current_target_exposure = 0.0
            self.current_signal = 0
            if bool(self.p.debug):
                side = "LONG" if position_size > 0 else ("SHORT" if position_size < 0 else "FLAT")
                
                # Build trailing extreme line based on position side
                trailing_line = ""
                if position_size > 0:  # LONG position
                    h_val = float(self._highest_since_entry) if self._highest_since_entry is not None else float('nan')
                    trailing_line = f"  Peak Since Entry:    ${h_val:.2f}  (stop trails from here)"
                elif position_size < 0:  # SHORT position
                    l_val = float(self._lowest_since_entry) if self._lowest_since_entry is not None else float('nan')
                    trailing_line = f"  Trough Since Entry:  ${l_val:.2f}  (stop trails from here)"
                
                print(
                    f"\n{'='*70}\n"
                    f"[{dt}] 🛑 ATR STOP TRIGGERED #{self._current_position_id}\n"
                    f"  Side:                {side}\n"
                    f"  Position Size:       {position_size:.0f} shares\n"
                    f"  Current Price:       ${float(c0):.2f}\n"
                    f"  ATR:                 ${float(atr_value) if atr_value is not None else float('nan'):.4f}\n"
                    f"  Stop Price:          ${float(atr_stop_price) if atr_stop_price is not None else float('nan'):.2f}\n"
                    f"{trailing_line}\n"
                    f"{'='*70}"
                )
            self.debug_rebalances.append(
                {
                    "date": dt,
                    "event": "atr_stop",
                    "price": float(c0),
                    "position_size": float(position_size),
                    "cash": float(self.broker.getcash()),
                    "total_value": float(self.broker.getvalue()),
                    "atr": float(atr_value) if atr_value is not None else None,
                    "atr_stop_price": float(atr_stop_price) if atr_stop_price is not None else None,
                    "highest_since_entry": float(self._highest_since_entry) if self._highest_since_entry is not None else None,
                    "lowest_since_entry": float(self._lowest_since_entry) if self._lowest_since_entry is not None else None,
                }
            )
            return

        # Store r_t for the next bar (so next bar we can use r_{t}^2 as r_{t-1}^2)
        self._last_return = r_t

        # B) rebalance schedule
        self._bars_since_rebalance += 1
        if self._bars_since_rebalance < int(self.p.holding_period_days):
            return

        # Reset counter now (even if we early-return later, this matches "every 21 bars try rebalance")
        self._bars_since_rebalance = 0

        # Need EWMA variance seeded before sizing
        if self._ewma_var_daily is None or not np.isfinite(self._ewma_var_daily):
            return
        if self._ewma_var_daily <= 0:
            return

        # C1) compute momentum vote average (direction + strength)
        vote_avg = mh.get("vote_avg") if isinstance(mh, dict) else None
        sign = mh.get("signal") if isinstance(mh, dict) else None
        n_votes = mh.get("n_votes") if isinstance(mh, dict) else None
        if vote_avg is None or sign is None or not n_votes:
            return

        # C2) annualise sigma from daily variance (already computed above)
        if sigma_ann is None:
            return

        # C3) compute target exposure via vol targeting
        # target = vote_avg * (target_vol / sigma_ann)
        base_target = float(self.p.volatility_target) / sigma_ann
        raw_target = float(vote_avg) * base_target

        # Clip to leverage cap
        cap = float(self.p.exposure_cap)
        target = float(np.clip(raw_target, -cap, +cap))

        # Record rebalance decision (before sending the order)
        self.debug_rebalances.append(
            {
                "date": dt,
                "event": "rebalance",
                "price": float(c0),
                "signal": int(sign),
                "momentum_cumret": float(momentum_cumret_12m) if momentum_cumret_12m is not None else None,
                "sigma_ann": float(sigma_ann) if sigma_ann is not None else None,
                "ewma_var_daily": float(self._ewma_var_daily) if self._ewma_var_daily is not None else None,
                "base_target_exposure": float(base_target),
                "vote_avg": float(vote_avg),
                "raw_target_exposure": float(raw_target),
                "cap": float(cap),
                "clipped_target_exposure": float(target),
                "equity": float(self.broker.getvalue()),
                "desired_size": None,  # filled below
                "position_size_before": float(position_size),
                "cash_before": float(self.broker.getcash()),
                "total_value_before": float(self.broker.getvalue()),
            }
        )

        # Place order to reach desired portfolio percentage in this single asset
        # Place order by *target size* derived from equity to avoid distortions from short proceeds
        # when shortcash=True. This makes realised exposure align with target exposure.
        equity = float(self.broker.getvalue())
        if not np.isfinite(equity) or equity <= 0:
            return
        desired_position_value = float(target) * equity
        desired_size = int(desired_position_value / float(c0))  # truncate toward 0 to avoid overshoot
        if bool(self.p.debug):
            votes = mh.get("votes") if isinstance(mh, dict) else {}
            cumrets = mh.get("cumrets") if isinstance(mh, dict) else {}
            vote_sum = mh.get("vote_sum") if isinstance(mh, dict) else None
            vote_avg = mh.get("vote_avg") if isinstance(mh, dict) else None
            direction = "LONG" if sign > 0 else ("SHORT" if sign < 0 else "FLAT")
            emoji = "📈" if sign > 0 else ("📉" if sign < 0 else "⏸️")
            
            # Format horizons aligned
            vote_lines = []
            for h in sorted(votes.keys()):
                v = votes.get(h)
                cr = cumrets.get(h)
                vote_lines.append(f"    {h:>4}:  {v:+2d}  (cumret={cr:+.4f})" if v is not None and cr is not None else f"    {h:>4}:  N/A")
            
            print(
                f"\n{'='*70}\n"
                f"[{dt}] {emoji} REBALANCE DECISION\n"
                f"{'─'*70}\n"
                f"  Multi-Horizon Voting:\n" + "\n".join(vote_lines) + f"\n"
                f"    Sum:   {vote_sum:+2d}  Avg={vote_avg:+.3f}  →  Signal={direction} ({sign:+d})\n"
                f"{'─'*70}\n"
                f"  Volatility & Sizing:\n"
                f"    σ(ann):          {float(sigma_ann):.4f}  ({float(sigma_ann)*100:.2f}%)\n"
                f"    Base Target:     {base_target:+.4f}x\n"
                f"    Vote-Scaled:     {raw_target:+.4f}x\n"
                f"    Cap:             ±{cap:.2f}x\n"
                f"    Clipped Target:  {target:+.4f}x\n"
                f"{'─'*70}\n"
                f"  Order:\n"
                f"    Equity:          ${equity:,.2f}\n"
                f"    Desired Size:    {desired_size:+d} shares  (@ ${float(c0):.2f})\n"
                f"{'='*70}"
            )
        # Patch the last rebalance record with desired_size for debugging
        if self.debug_rebalances and self.debug_rebalances[-1].get("event") == "rebalance":
            self.debug_rebalances[-1]["desired_size"] = desired_size
        order = self.order_target_size(target=desired_size)
        if order is not None:
            try:
                self._order_meta[int(order.ref)] = {
                    "reason": "rebalance",
                    "position_id_before": int(self._current_position_id),
                    "target_exposure": float(target),
                    "desired_size": int(desired_size),
                    "signal": int(sign),
                }
            except Exception:
                pass

        # Cache for inspection
        self.current_target_exposure = target
        self.current_signal = sign
        self.current_sigma_ann = sigma_ann
        self.exposure_history.append((self.data.datetime.date(0), target))

        if self.p.print_rebalance:
            dt = self.data.datetime.date(0)
            print(
                f"[{dt}] rebalance: sign={sign:+d} sigma_ann={sigma_ann:.4f} "
                f"raw={raw_target:.4f} target={target:.4f}"
            )

    # NOTE: Do not re-define notify_trade below. Python keeps only the last definition.
    # Trade close printing (if needed) should be handled here to avoid overriding debug logging.
