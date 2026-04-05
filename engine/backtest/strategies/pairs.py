import backtrader as bt
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller
from collections import deque


class PairTrading(bt.Strategy):
    params = dict(
        # 交易信号
        lookback=20,
        entry=2.0,
        exit=0.5,

        # 对冲系数
        hedge_ratio=1.0,
        dynamic_hedge=False,
        hedge_lookback=60,
        hedge_freq=5,

        # 协整检测
        ci_lookback=120,
        ci_alpha=0.05,
        ci_freq=5,
        ci_confirm=1,
        breakdown_exit=True,
        cooldown_bars=20,

        # 数值稳定
        use_log_for_ci=True,
        min_std=1e-8,

        # 仓位与风控新增
        gross_exposure=1.0,              # 总名义敞口
        hedge_clip=(0.05, 10.0),         # |beta| 的裁剪范围，避免极端放大
        stop_z=None,                     # 例如 4.0：z 继续恶化超过 4σ 强平
        stop_pnl_pct=None,               # 例如 -0.05：配对组合亏损 -5% 强平
        max_holding_bars=None,           # 例如 40：持仓超过 40 根强平
    )

    def __init__(self):
        self.data1 = self.datas[0]
        self.data2 = self.datas[1]

        self.current_alpha = 0.0
        self.current_hedge = float(self.p.hedge_ratio)  # beta
        self._spreads = deque(maxlen=self.p.lookback)
        self.last_ci_pvalue = None
        self.cointegrated = False
        self._not_ci_count = 0
        self._cooldown_until = None
        self._bar = 0

        # 记录持仓入场信息用于 PnL 止损/计时
        self._in_trade = False
        self._bars_in_trade = 0
        self._entry = None  # dict(price1, price2, w1, w2)

    # ---------- 工具 ----------
    def _log(self, msg):
        dt = self.data1.datetime.date(0)
        print(f"[{dt}] {msg}")

    def _get_prices(self, window):
        if len(self.data1) < window or len(self.data2) < window:
            return np.array([]), np.array([])
        y = np.asarray(self.data1.close.get(size=window), dtype=float)
        x = np.asarray(self.data2.close.get(size=window), dtype=float)
        if y.size < window or x.size < window:
            return np.array([]), np.array([])
        mask = np.isfinite(y) & np.isfinite(x)
        y, x = y[mask], x[mask]
        if y.size < 3 or x.size < 3:
            return np.array([]), np.array([])
        return y, x

    def _ols_hedge(self, window=None):
        w = window or self.p.hedge_lookback
        y, x = self._get_prices(w)
        if y.size == 0 or x.size == 0:
            return self.current_alpha, self.current_hedge
        if np.ptp(x) == 0:
            return self.current_alpha, self.current_hedge
        try:
            X = sm.add_constant(x.reshape(-1, 1), has_constant='add')
            model = sm.OLS(y, X).fit()
            params = np.asarray(model.params, dtype=float)
            if params.shape[0] >= 2 and np.isfinite(params).all():
                alpha, beta = float(params[0]), float(params[1])
                # 裁剪 |beta|，但保留符号
                beta_sign = np.sign(beta) if beta != 0 else 1.0
                beta_mag = np.clip(abs(beta), self.p.hedge_clip[0], self.p.hedge_clip[1])
                return alpha, beta_sign * beta_mag
            else:
                return self.current_alpha, self.current_hedge
        except Exception:
            return self.current_alpha, self.current_hedge

    def _compute_spread_now(self, alpha, beta):
        return float(self.data1.close[0] - (alpha + beta * self.data2.close[0]))

    def _zscore_from_buffer(self, spread_now):
        self._spreads.append(spread_now)
        if len(self._spreads) < self.p.lookback:
            return None
        arr = np.asarray(self._spreads, dtype=float)
        mean = arr.mean()
        std = arr.std(ddof=1)
        std = max(std, self.p.min_std)
        return (spread_now - mean) / std

    def _check_cointegration(self):
        w = self.p.ci_lookback
        y, x = self._get_prices(w)
        if y.size == 0 or x.size == 0:
            return (False, None)
        if self.p.use_log_for_ci:
            y = np.log(np.maximum(y, 1e-12))
            x = np.log(np.maximum(x, 1e-12))
        try:
            _, pval_eg, _ = coint(y, x)
            X = sm.add_constant(x.reshape(-1, 1), has_constant='add')
            model = sm.OLS(y, X).fit()
            resid = y - model.predict(X)
            ci_adf = False
            pval_adf = None
            if resid.size >= 5 and np.ptp(resid) > 0:
                _, pval_adf, *_ = adfuller(resid, autolag='AIC')
                ci_adf = (pval_adf < self.p.ci_alpha)
            cointegrated = (pval_eg < self.p.ci_alpha) and ci_adf
            return (cointegrated, (pval_eg, pval_adf))
        except Exception:
            return (False, None)

    def _in_cooldown(self):
        return (self._cooldown_until is not None) and (self._bar < self._cooldown_until)

    def _weights_from_beta(self, direction):
        """
        正确处理 beta 的符号：
        - 令 B = |beta|（裁剪后）用于权重大小
        - signb = sign(beta) 用于第二条腿方向
        - direction=+1: 做多价差（买 y，卖 signb * x）
        - direction=-1: 做空价差（卖 y，买 signb * x）
        """
        beta = self.current_hedge
        signb = 1.0 if beta == 0 else np.sign(beta)
        B = max(abs(beta), 1e-12)
        G = float(self.p.gross_exposure)
        w1_abs = G / (1.0 + B)
        w2_abs = G - w1_abs
        # y 的方向 = direction
        w1 = direction * w1_abs
        # x 的方向 = -direction * sign(beta)
        w2 = -direction * signb * w2_abs
        return w1, w2

    def _set_targets_by_hedge(self, direction):
        w1, w2 = self._weights_from_beta(direction)
        self.order_target_percent(data=self.data1, target=w1)
        self.order_target_percent(data=self.data2, target=w2)
        self._log(
            f"Target weights set: {self.data1._name}={w1:.3f}, {self.data2._name}={w2:.3f}, "
            f"alpha={self.current_alpha:.4f}, beta={self.current_hedge:.4f}"
        )
        # 记录入场信息
        self._in_trade = True
        self._bars_in_trade = 0
        self._entry = dict(
            p1=float(self.data1.close[0]),
            p2=float(self.data2.close[0]),
            w1=float(w1),
            w2=float(w2),
            dir=int(np.sign(direction)),  # +1 long spread, -1 short spread
        )

    def _flat(self):
        self.order_target_percent(data=self.data1, target=0.0)
        self.order_target_percent(data=self.data2, target=0.0)
        self._in_trade = False
        self._entry = None
        self._bars_in_trade = 0
        self._log("Flat all positions")

    def _pair_pnl_pct(self):
        """按入场权重近似计算组合收益（不考虑中途再平衡）"""
        if not self._in_trade or not self._entry:
            return 0.0
        p1_now = float(self.data1.close[0])
        p2_now = float(self.data2.close[0])
        r1 = (p1_now / max(self._entry["p1"], 1e-12)) - 1.0
        r2 = (p2_now / max(self._entry["p2"], 1e-12)) - 1.0
        return self._entry["w1"] * r1 + self._entry["w2"] * r2

    # ---------- 交易主流程 ----------
    def next(self):
        self._bar += 1

        # 动态 hedge
        if self.p.dynamic_hedge and (self._bar % self.p.hedge_freq == 0):
            self.current_alpha, self.current_hedge = self._ols_hedge(self.p.hedge_lookback)

        spread_now = self._compute_spread_now(self.current_alpha, self.current_hedge)
        z = self._zscore_from_buffer(spread_now)

        # 协整检测
        if self._bar % self.p.ci_freq == 0:
            ci_ok, pval = self._check_cointegration()
            self.last_ci_pvalue = pval
            old = self.cointegrated
            self.cointegrated = bool(ci_ok)
            if self.cointegrated:
                self._not_ci_count = 0
            else:
                self._not_ci_count += 1
            if (old != self.cointegrated) or (pval is not None):
                self._log(f"CI check: cointegrated={self.cointegrated}, p={pval if pval is not None else 'NA'}, "
                          f"alpha={self.current_alpha:.4f}, beta={self.current_hedge:.4f}")
            if (not self.cointegrated) and self.p.breakdown_exit and (self._not_ci_count >= self.p.ci_confirm):
                if self.getposition(self.data1).size or self.getposition(self.data2).size:
                    self._log("Cointegration breakdown confirmed → exit immediately")
                    self._flat()
                self._cooldown_until = self._bar + int(self.p.cooldown_bars)

        pos1 = self.getposition(self.data1).size
        pos2 = self.getposition(self.data2).size

        # 冷静期内：只按 z 收敛平仓
        if self._in_cooldown():
            if (pos1 or pos2) and (z is not None) and (abs(z) < self.p.exit):
                self._log(f"Exit on mean reversion (cooldown) | z={z:.2f}")
                self._flat()
            return

        # 未协整：禁止新开仓，仅按 z 收敛平仓
        if not self.cointegrated:
            if (pos1 or pos2) and (z is not None) and (abs(z) < self.p.exit):
                self._log(f"Exit on mean reversion (no CI) | z={z:.2f}")
                self._flat()
            return

        if z is None:
            return

        # 已持仓：风控 + 均值回归离场
        if pos1 or pos2:
            self._bars_in_trade += 1

            # 1) 硬止损：z 继续恶化过阈
            if (self.p.stop_z is not None) and (abs(z) >= float(self.p.stop_z)):
                self._log(f"Hard stop by |z| >= {self.p.stop_z} (z={z:.2f})")
                self._flat()
                return

            # 2) 硬止损：组合收益跌破阈值
            if self.p.stop_pnl_pct is not None and self._in_trade:
                pnl_pct = self._pair_pnl_pct()
                if pnl_pct <= float(self.p.stop_pnl_pct):
                    self._log(f"Hard stop by PnL {pnl_pct:.2%} <= {self.p.stop_pnl_pct:.2%}")
                    self._flat()
                    return

            # 3) 时间止损
            if self.p.max_holding_bars is not None and self._bars_in_trade >= int(self.p.max_holding_bars):
                self._log(f"Time stop after {self._bars_in_trade} bars")
                self._flat()
                return

            # 4) 正常均值回归退出
            if abs(z) < self.p.exit:
                self._log(f"Exit on mean reversion | z={z:.2f}")
                self._flat()
            return

        # 无持仓 → 入场
        if z > self.p.entry:
            self._log(f"Enter SHORT spread | z={z:.2f}")
            self._set_targets_by_hedge(direction=-1)
        elif z < -self.p.entry:
            self._log(f"Enter LONG spread | z={z:.2f}")
            self._set_targets_by_hedge(direction=+1)
