import math
from typing import Optional

import backtrader as bt
import numpy as np


class TrendVolTarget(bt.Strategy):
    """
    Single-asset trend following with volatility targeting.

    - Signal: sign of k-month cumulative log returns (no look-ahead).
    - Volatility: EWMA variance on daily log returns, annualized by days_in_year.
    - Target exposure: sign * (volatility_target / sigma_annualized), clipped to [-exposure_cap, +exposure_cap].
    - Rebalance: every holding_period_days.

    Assumptions:
    - Data feed uses adjusted close as the close price (e.g., yfinance with auto_adjust=True).
    - Daily frequency bars; days_in_year should match the convention across the project.
    """

    params = dict(
        momentum_months=12,          # k months for momentum lookback (integer)
        ewma_com=60,                # Center-of-Mass for EWMA; lambda = com / (1 + com)
        holding_period_days=21,     # rebalance every h trading days
        exposure_cap=10.0,           # absolute cap for leverage (e.g., 1.0 means no leverage)
        volatility_target=0.40,     # annualized target volatility (e.g., 40%)

        # Conventions
        days_in_month=21,
        days_in_year=261,

        # Numerics
        use_log_return=True,
        min_required_bars=5,        # minimum bars to start computing returns safely
    )

    def __init__(self):
        # State for EWMA variance
        self._ewma_var: Optional[float] = None
        self._last_return: Optional[float] = None  # r_{t-1}

        # Rebalance scheduler
        self._bars_since_rebalance: int = 0

        # Cache last computed target (useful for analyzers/printing)
        self.current_target_exposure: Optional[float] = None

        # Precompute lambda from Center-of-Mass per spec: lambda = com / (1 + com)
        com = float(self.p.ewma_com)
        self._lambda = com / (1.0 + com) if com >= 0 else 0.0

    def _enough_data_for_momentum(self) -> bool:
        lookback_days = int(self.p.momentum_months) * int(self.p.days_in_month)
        # Need lookback_days + 1 closes to form lookback_days returns (and exclude current return)
        return len(self.data) >= max(self.p.min_required_bars, lookback_days + 1)

    def _momentum_sign(self) -> Optional[int]:
        """
        Compute momentum sign over the past k-months of daily log returns.
        Excludes the current bar's return to avoid look-ahead.
        Returns +1, -1, or 0; None if insufficient data.
        """
        lookback_days = int(self.p.momentum_months) * int(self.p.days_in_month)
        if lookback_days <= 0:
            return 0
        if not self._enough_data_for_momentum():
            return None

        closes = np.asarray(self.data.close.get(size=lookback_days + 1), dtype=float)
        if closes.size < (lookback_days + 1):
            return None

        # Daily log returns over the window (size = lookback_days), last element aligns with current bar
        rets_all = np.log(closes[1:] / closes[:-1])
        # Exclude the most recent return (current bar) to avoid look-ahead
        rets_past = rets_all[:-1] if rets_all.size > 1 else rets_all

        if rets_past.size == 0 or not np.isfinite(rets_past).all():
            return None

        cum_ret = float(np.sum(rets_past))
        if cum_ret > 0:
            return 1
        if cum_ret < 0:
            return -1
        return 0

    def _update_ewma_variance(self, r_prev_sq: float) -> None:
        """
        Update EWMA variance using r_{t-1}^2: v_t = lambda * v_{t-1} + (1 - lambda) * r_{t-1}^2
        """
        lam = self._lambda
        if self._ewma_var is None:
            self._ewma_var = float(r_prev_sq)
        else:
            self._ewma_var = float(lam * self._ewma_var + (1.0 - lam) * r_prev_sq)

    def next(self):
        # Need at least 2 bars to compute the first return
        if len(self.data) < 2:
            return

        # Compute today's log return r_t based on adjusted close
        c0 = float(self.data.close[0])
        c1 = float(self.data.close[-1])
        if c1 <= 0 or c0 <= 0:
            # Skip if prices are non-positive; do not place orders
            return

        r_t = math.log(c0 / c1) if self.p.use_log_return else (c0 / c1 - 1.0)

        # Update EWMA variance using r_{t-1}^2 if available
        if self._last_return is not None and np.isfinite(self._last_return):
            self._update_ewma_variance(r_prev_sq=float(self._last_return ** 2))

        # Store r_t for the next step
        self._last_return = r_t

        # Scheduling: only rebalance every holding_period_days, and only when we have enough data
        self._bars_since_rebalance += 1
        if self._bars_since_rebalance < int(self.p.holding_period_days):
            return
        if not self._enough_data_for_momentum():
            return

        # Compute momentum sign
        sign = self._momentum_sign()
        if sign is None:
            return

        # Annualized sigma from EWMA variance; require that EWMA has been seeded
        if self._ewma_var is None or not np.isfinite(self._ewma_var) or self._ewma_var <= 0.0:
            return
        sigma_annualized = math.sqrt(float(self.p.days_in_year) * self._ewma_var)
        if not np.isfinite(sigma_annualized) or sigma_annualized <= 0.0:
            return

        # Target exposure with cap
        raw = float(sign) * float(self.p.volatility_target) / sigma_annualized
        cap = float(self.p.exposure_cap)
        target = float(np.clip(raw, -cap, +cap))

        # Rebalance
        # Use order_target_percent to directly set the portfolio exposure for this asset
        self.order_target_percent(target=target)
        self.current_target_exposure = target

        # Reset counter after rebalance
        self._bars_since_rebalance = 0

    def notify_trade(self, trade):
        # Minimal useful logging
        if trade.isclosed:
            pnl = float(getattr(trade.pnl, "net", trade.pnl))
            print(f"[{self.data.datetime.date(0)}] Trade closed: PnL={pnl:.2f}")



