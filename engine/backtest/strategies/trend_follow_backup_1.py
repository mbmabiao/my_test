import math
from typing import Optional

import backtrader as bt
import numpy as np


class TrendVolTarget21D(bt.Strategy):
    """
    Single-asset trend following with volatility targeting (EWMA),
    rebalanced every fixed number of trading days (e.g. 21).

    Core idea
    ---------
    1) Trend / direction (signal):
       - Compute cumulative return over a lookback window (e.g. 12 months ~ 252 trading days),
         then apply thresholds: +1 (long) if cumret > long_threshold,
         -1 (short) if cumret < short_threshold, otherwise 0 (flat).
       - IMPORTANT: to avoid look-ahead, the signal uses returns up to t-1 (yesterday),
         NOT including today's return on bar t.

    2) Risk / volatility estimate:
       - EWMA variance on daily returns:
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
        # --- Trend signal lookback (choose ONE convention and keep consistent) ---
        momentum_months=12,        # k months
        days_in_month=21,          # 21 -> 12*21=252 trading days lookback
        use_log_return=True,       # True: log returns; False: simple returns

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
    )

    def __init__(self):
        # EWMA daily variance state (var on daily returns, NOT annualised)
        self._ewma_var_daily: Optional[float] = None

        # Store last computed daily return r_t so next bar we can update EWMA with r_{t-1}^2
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

        # Convert COM to EWMA decay parameter (Backtrader doesn't enforce a standard; we define it)
        # Common pandas relationship: alpha = 1/(1+com), so lam = 1-alpha = com/(1+com)
        com = float(self.p.ewma_com)
        self._lam = com / (1.0 + com) if com >= 0 else 0.0 

        # ATR indicator for stop loss
        self.atr = bt.indicators.ATR(self.data, period=int(self.p.atr_period))

    # ---------- Helper: compute today's return r_t ----------
    def _calc_return(self, c0: float, c1: float) -> float:
        """
        Compute return from previous close c1 to current close c0.

        If use_log_return:
            r_t = log(c0 / c1)
        else:
            r_t = c0/c1 - 1
        """
        if self.p.use_log_return:
            return math.log(c0 / c1)
        return (c0 / c1) - 1.0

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

    # ---------- Helper: get cumulative return for momentum (for Excel export) ----------
    def _get_momentum_cumret(self) -> Optional[float]:
        """
        Compute cumulative return over the lookback window (same as used for signal).
        
        Returns the cumulative return value (not just sign), for Excel debugging.
        Returns None if insufficient data.
        """
        lookback_days = int(self.p.momentum_months) * int(self.p.days_in_month)
        if lookback_days <= 0:
            return 0.0

        needed_closes = lookback_days + 1
        if len(self.data) < max(int(self.p.min_bars), needed_closes):
            return None

        closes = np.asarray(self.data.close.get(size=needed_closes), dtype=float)
        if closes.size < needed_closes or np.any(closes <= 0) or not np.isfinite(closes).all():
            return None

        # Returns for each day in the window
        if self.p.use_log_return:
            rets = np.log(closes[1:] / closes[:-1])
        else:
            rets = closes[1:] / closes[:-1] - 1.0

        # Exclude the most recent return to avoid look-ahead
        rets_past = rets[:-1]
        if rets_past.size == 0 or not np.isfinite(rets_past).all():
            return None

        return float(np.sum(rets_past))

    # ---------- Helper: momentum sign based on past returns ----------
    def _momentum_sign(self) -> Optional[int]:
        """
        Compute sign of cumulative returns over the lookback window.

        IMPORTANT: We exclude the most recent return (current bar's return).
        That is, we use returns ending at t-1.

        Returns:
            +1 / -1 / 0, or None if insufficient data.
        """
        cum_ret = self._get_momentum_cumret()
        if cum_ret is None:
            return None
        
        long_thresh = float(self.p.signal_long_threshold)
        short_thresh = float(self.p.signal_short_threshold)

        if cum_ret > long_thresh:
            return 1
        if cum_ret < short_thresh:
            return -1
        return 0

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
            })
            self.daily_records.append(daily_record)
            return

        # A) compute today's return r_t (based on close-to-close)
        r_t = self._calc_return(c0=c0, c1=c1)
        simple_return = (c0 / c1) - 1.0

        # Update EWMA variance using r_{t-1}^2 (no look-ahead)
        if self._last_return is not None and np.isfinite(self._last_return):
            self._update_ewma_var_daily(r_prev_sq=float(self._last_return ** 2))

        # Compute annualized sigma from current EWMA variance
        sigma_ann = None
        if self._ewma_var_daily is not None and np.isfinite(self._ewma_var_daily) and self._ewma_var_daily > 0:
            sigma_ann = math.sqrt(float(self.p.days_in_year) * float(self._ewma_var_daily))
            sigma_ann = max(sigma_ann, float(self.p.sigma_floor))

        # Compute momentum cumulative return for this bar
        momentum_cumret = self._get_momentum_cumret()

        # ATR stop calculation
        atr_value = float(self.atr[0]) if np.isfinite(self.atr[0]) else None
        atr_stop_price = None
        atr_stop_triggered = False
        if atr_value is not None and np.isfinite(atr_value):
            position = self.getposition(self.data)
            if position.size > 0:
                atr_stop_price = float(position.price) - float(self.p.atr_mult) * atr_value
                if c0 <= atr_stop_price:
                    atr_stop_triggered = True
            elif position.size < 0:
                atr_stop_price = float(position.price) + float(self.p.atr_mult) * atr_value
                if c0 >= atr_stop_price:
                    atr_stop_triggered = True

        # Update daily record with calculated values
        daily_record.update({
            'return': simple_return,
            'log_return': r_t if self.p.use_log_return else math.log(c0 / c1),
            'ewma_var_daily': self._ewma_var_daily,
            'ewma_sigma_ann': sigma_ann,
            'momentum_cumret': momentum_cumret,
            'signal': self.current_signal,
            'atr': atr_value,
            'atr_stop_price': atr_stop_price,
            'atr_stop_triggered': atr_stop_triggered,
        })
        self.daily_records.append(daily_record)

        if atr_stop_triggered:
            self.close()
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

        # C1) compute momentum sign (direction)
        sign = self._momentum_sign()
        if sign is None:
            return

        # C2) annualise sigma from daily variance (already computed above)
        if sigma_ann is None:
            return

        # C3) compute target exposure via vol targeting
        # target = sign * (target_vol / sigma_ann)
        raw_target = float(sign) * float(self.p.volatility_target) / sigma_ann

        # Clip to leverage cap
        cap = float(self.p.exposure_cap)
        target = float(np.clip(raw_target, -cap, +cap))

        # Place order to reach desired portfolio percentage in this single asset
        # For single-asset system, this directly maps to exposure/leverage.
        self.order_target_percent(target=target)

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

    def notify_trade(self, trade):
        """
        Optional: print trade closes.
        trade.pnlcomm is net PnL (after commissions) if commissions are configured.
        """
        if trade.isclosed:
            dt = self.data.datetime.date(0)
            print(f"[{dt}] Trade closed: PnL(net)={float(trade.pnlcomm):.2f}")
