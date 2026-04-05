import backtrader as bt
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller


class PairTrading(bt.Strategy):
    params = dict(
        # 交易信号
        lookback=20,            # 用于 z 的回归/统计窗口（建议 20~60）
        entry=2.0,
        exit=0.5,

        # 对冲系数（保留接口，但实际用 log 回归得到的 β）
        hedge_ratio=1.0,        # 初始占位
        dynamic_hedge=True,     # 建议开启：每根都用最新回归β
        hedge_lookback=60,      # 若与 lookback 不同，可在下方选择使用哪个窗口
        hedge_freq=5,           # 若想低频更新β，可用此频率门控（dynamic_hedge=True时生效）

        # 协整检测（与回归同用 log 价格）
        ci_lookback=120,
        ci_alpha=0.05,
        ci_freq=5,
        ci_confirm=1,
        breakdown_exit=True,
        cooldown_bars=20,

        # 数值稳定
        min_std=1e-8,
        hedge_clip=(0.05, 10.0),  # |beta| 的裁剪范围

        # 仓位与风控
        gross_exposure=1.0,       # 多|空名义之和
        stop_z=None,              # 例如 4.0
        stop_pnl_pct=None,        # 例如 -0.05
        max_holding_bars=None,    # 例如 40
    )

    def __init__(self):
        self.data1 = self.datas[0]  # y
        self.data2 = self.datas[1]  # x

        self.current_alpha = 0.0
        self.current_hedge = float(self.p.hedge_ratio)  # beta
        self.last_ci_pvalue = None
        self.cointegrated = False
        self._not_ci_count = 0
        self._cooldown_until = None
        self._bar = 0

        # 持仓记录
        self._in_trade = False
        self._bars_in_trade = 0
        self._entry = None  # dict(p1,p2,w1,w2,dir)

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
        mask = np.isfinite(y) & np.isfinite(x) & (y > 0) & (x > 0)
        y, x = y[mask], x[mask]
        if y.size < 5 or x.size < 5:
            return np.array([]), np.array([])
        return y, x

    def _log_regression_resid_z(self, window):
        """
        用 log 价格做 OLS：log y = alpha + beta * log x + resid
        返回：(z_now, alpha, beta, resid_now)
        z 使用 “窗口内 resid[:-1] 的均值/方差”，最后一个点为当期 resid。
        """
        y, x = self._get_prices(window)
        if y.size == 0 or x.size == 0:
            return None

        Ly = np.log(y)
        Lx = np.log(x)
        if np.ptp(Lx) == 0:
            return None

        X = sm.add_constant(Lx, has_constant='add')
        model = sm.OLS(Ly, X).fit()
        params = np.asarray(model.params, dtype=float)
        if params.shape[0] < 2 or not np.isfinite(params).all():
            return None

        alpha, beta = float(params[0]), float(params[1])

        # 裁剪 |beta|，保留符号
        beta_sign = np.sign(beta) if beta != 0 else 1.0
        beta_mag = float(np.clip(abs(beta), self.p.hedge_clip[0], self.p.hedge_clip[1]))
        beta = beta_sign * beta_mag

        resid = Ly - model.predict(X)
        if resid.size < 5 or np.ptp(resid) == 0:
            return None

        mu = float(resid[:-1].mean())
        sd = float(resid[:-1].std(ddof=1))
        sd = max(sd, self.p.min_std)
        z_now = float((resid[-1] - mu) / sd)
        return z_now, alpha, beta, float(resid[-1])

    def _check_cointegration(self):
        """
        与回归口径一致：使用 log 价格做 EG + ADF（对回归残差）。
        """
        w = self.p.ci_lookback
        y, x = self._get_prices(w)
        if y.size == 0 or x.size == 0:
            return (False, None)

        Ly = np.log(y)
        Lx = np.log(x)
        try:
            # EG：直接对 log 价格
            _, pval_eg, _ = coint(Ly, Lx)

            # ADF：对回归残差
            X = sm.add_constant(Lx, has_constant='add')
            model = sm.OLS(Ly, X).fit()
            resid = Ly - model.predict(X)

            ci_adf = False
            pval_adf = None
            if resid.size >= 8 and np.ptp(resid) > 0:
                _, pval_adf, *_ = adfuller(resid, autolag='AIC')
                ci_adf = (pval_adf < self.p.ci_alpha)

            cointegrated = (pval_eg < self.p.ci_alpha) and ci_adf
            return (cointegrated, (pval_eg, pval_adf))
        except Exception:
            return (False, None)

    def _weights_from_beta_log(self, direction, beta):
        """
        将 (1, -beta) 比例映射为资金权重，使组合 log return ~ Δ残差（同向）。
        不强行美元中性（两腿无法同时满足 1:beta 与净额=0），
        但保证总名义 = gross_exposure。
        """
        B = max(abs(beta), 1e-12)
        signb = 1.0 if beta == 0 else np.sign(beta)
        G = float(self.p.gross_exposure)

        w1_abs = G / (1.0 + B)          # y 权重的绝对值
        w2_abs = G - w1_abs             # x 权重的绝对值

        w_y = direction * w1_abs
        w_x = direction * (-signb * w2_abs)   # 按 -beta 的方向
        return w_y, w_x

    def _set_targets_by_beta(self, direction, alpha, beta):
        w1, w2 = self._weights_from_beta_log(direction, beta)
        self.order_target_percent(data=self.data1, target=w1)
        self.order_target_percent(data=self.data2, target=w2)
        self._log(
            f"Target weights set: {self.data1._name}={w1:.3f}, {self.data2._name}={w2:.3f}, "
            f"alpha(log)={alpha:.4f}, beta(log)={beta:.4f}"
        )
        # 记录入场
        self._in_trade = True
        self._bars_in_trade = 0
        self._entry = dict(
            p1=float(self.data1.close[0]),
            p2=float(self.data2.close[0]),
            w1=float(w1),
            w2=float(w2),
            dir=int(np.sign(direction)),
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

        # --- 残差 z（log 回归口径） ---
        # 你可以选择用 self.p.lookback 或 self.p.hedge_lookback 做回归窗口；
        # 建议：用 lookback 以与 z 统计口径一致。
        z_pack = self._log_regression_resid_z(self.p.lookback)
        if z_pack is None:
            return
        z, alpha_now, beta_now, resid_now = z_pack

        # 动态更新当前 α、β（若开启门控则按频率更新）
        if self.p.dynamic_hedge:
            if (self._bar % max(1, int(self.p.hedge_freq))) == 0:
                self.current_alpha, self.current_hedge = alpha_now, beta_now
        else:
            # 即便不更新 current_hedge，交易时仍使用本次回归的 beta_now 保持一致
            pass

        # --- 协整检测（log 口径） ---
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
                          f"alpha(log)={alpha_now:.4f}, beta(log)={beta_now:.4f}")
            if (not self.cointegrated) and self.p.breakdown_exit and (self._not_ci_count >= self.p.ci_confirm):
                if self.getposition(self.data1).size or self.getposition(self.data2).size:
                    self._log("Cointegration breakdown confirmed → exit immediately")
                    self._flat()
                self._cooldown_until = self._bar + int(self.p.cooldown_bars)

        pos1 = self.getposition(self.data1).size
        pos2 = self.getposition(self.data2).size

        # 冷静期内：只按 z 收敛平仓
        if (self._cooldown_until is not None) and (self._bar < self._cooldown_until):
            if (pos1 or pos2) and (abs(z) < self.p.exit):
                self._log(f"Exit on mean reversion (cooldown) | z={z:.2f}")
                self._flat()
            return

        # 未协整：禁止新开仓，仅按 z 收敛平仓
        if not self.cointegrated:
            if (pos1 or pos2) and (abs(z) < self.p.exit):
                self._log(f"Exit on mean reversion (no CI) | z={z:.2f}")
                self._flat()
            return

        # 已持仓：风控 + 均值回归离场
        if pos1 or pos2:
            self._bars_in_trade += 1

            if (self.p.stop_z is not None) and (abs(z) >= float(self.p.stop_z)):
                self._log(f"Hard stop by |z| >= {self.p.stop_z} (z={z:.2f})")
                self._flat()
                return

            if self.p.stop_pnl_pct is not None and self._in_trade:
                pnl_pct = self._pair_pnl_pct()
                if pnl_pct <= float(self.p.stop_pnl_pct):
                    self._log(f"Hard stop by PnL {pnl_pct:.2%} <= {self.p.stop_pnl_pct:.2%}")
                    self._flat()
                    return

            if self.p.max_holding_bars is not None and self._bars_in_trade >= int(self.p.max_holding_bars):
                self._log(f"Time stop after {self._bars_in_trade} bars")
                self._flat()
                return

            if abs(z) < self.p.exit:
                self._log(f"Exit on mean reversion | z={z:.2f}")
                self._flat()
            return

        # 无持仓 → 入场（方向：ε高= y相对贵 → 做空y做多x；ε低= y相对便宜 → 做多y做空x）
        if z > self.p.entry:
            self._log(f"Enter SHORT spread | z={z:.2f}")
            self._set_targets_by_beta(direction=-1, alpha=alpha_now, beta=beta_now)
        elif z < -self.p.entry:
            self._log(f"Enter LONG spread | z={z:.2f}")
            self._set_targets_by_beta(direction=+1, alpha=alpha_now, beta=beta_now)
