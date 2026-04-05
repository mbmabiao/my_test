# bt_runner.py
import backtrader as bt
import yfinance as yf
import pandas as pd
from typing import List, Union, Dict, Any, Optional, Callable

from strategies.pairs_v2 import PairTrading


# ============ 数据层 ============
def load_df(
    ticker: str,
    start: str = "2020-01-01",
    end: Optional[str] = None,
    auto_adjust: bool = True,
    interval: str = "1d",
) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        interval=interval,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise ValueError(f"[load_df] Empty dataframe for {ticker}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[load_df] Missing columns for {ticker}: {missing}")

    return df


def select_close_series(df: pd.DataFrame) -> pd.Series:
    """
    Return the close-like price series consistent with Backtrader's PandasData default.
    Prefer 'Close' (which is adjusted if load_df used auto_adjust=True). Fallbacks if needed.
    """
    for col in ("Close", "Adj Close", "close", "adj_close", "AdjClose"):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    raise ValueError("No close-like column found in dataframe.")


def make_feeds(
    data_or_tickers: List[Union[str, pd.DataFrame]],
    start: str = "2020-01-01",
    end: Optional[str] = None,
) -> List[bt.feeds.PandasData]:
    feeds = []
    for i, item in enumerate(data_or_tickers):
        if isinstance(item, str):
            df = load_df(item, start=start, end=end)
            name = item
        elif isinstance(item, pd.DataFrame):
            df = item
            name = f"Asset{i}"
        else:
            raise TypeError("Each item must be a ticker str or a pandas.DataFrame.")
        feeds.append(bt.feeds.PandasData(dataname=df, name=name))
    return feeds


# ============ 分析器工具 ============
def add_default_analyzers(cerebro: bt.Cerebro):
    cerebro.addanalyzer(bt.analyzers.SharpeRatio_A, _name="sharpe_a")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")


def analyzers_to_dict(strat: bt.Strategy) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # Sharpe
    try:
        sa = strat.analyzers.sharpe_a.get_analysis()
        out["sharpe_a"] = sa.get("sharperatio") if isinstance(sa, dict) else sa
    except Exception:
        out["sharpe_a"] = None

    # Drawdown
    try:
        dd = strat.analyzers.drawdown.get_analysis()
        out["drawdown_current_pct"] = dd.get("drawdown")
        out["drawdown_current_money"] = dd.get("moneydown")
        md = dd.get("max", {})
        out["max_drawdown_pct"] = md.get("drawdown")
        out["max_drawdown_money"] = md.get("moneydown")
    except Exception:
        out.update(
            dict(
                drawdown_current_pct=None,
                drawdown_current_money=None,
                max_drawdown_pct=None,
                max_drawdown_money=None,
            )
        )

    # Trades
    try:
        tr = strat.analyzers.trades.get_analysis()
        total = tr.get("total", {})
        won = tr.get("won", {})
        lost = tr.get("lost", {})
        pnl_net = tr.get("pnl", {}).get("net", {})
        out.update(
            dict(
                trades_total=total.get("total"),
                trades_closed=total.get("closed"),
                trades_open=total.get("open"),
                wins=won.get("total"),
                losses=lost.get("total"),
                pnl_total=pnl_net.get("total"),
                pnl_avg=pnl_net.get("average"),
            )
        )
    except Exception:
        out.update(
            dict(
                trades_total=None,
                trades_closed=None,
                trades_open=None,
                wins=None,
                losses=None,
                pnl_total=None,
                pnl_avg=None,
            )
        )

    # Returns
    try:
        r = strat.analyzers.returns.get_analysis()
        out.update(
            dict(
                rtot=r.get("rtot"),
                rnorm=r.get("rnorm"),
                rnorm100=r.get("rnorm100"),
                ravg=r.get("ravg"),
            )
        )
    except Exception:
        out.update(dict(rtot=None, rtot100=None, rnorm=None, rnorm100=None, ravg=None))

    # === 新增：带回策略关键运行时指标（若存在）===
    for k in ["current_hedge", "cointegrated", "last_ci_pvalue"]:
        out[k] = getattr(strat, k, None)

    return out


def pretty_print_result(res: Dict[str, Any]):
    print("\n=== Backtest Result ===")
    print(f"Sharpe (annualized): {res.get('sharpe_a')}")
    print(
        "Max Drawdown: "
        f"{res.get('max_drawdown_pct'):.2f}% "
        f"(${res.get('max_drawdown_money'):.2f})"
        if res.get("max_drawdown_pct") is not None
        else "Max Drawdown: N/A"
    )
    print(
        "Trades: total={0}, closed={1}, open={2}, wins={3}, losses={4}".format(
            res.get("trades_total"),
            res.get("trades_closed"),
            res.get("trades_open"),
            res.get("wins"),
            res.get("losses"),
        )
    )
    print(
        "PnL: total={0:.2f}, avg/trade={1:.2f}".format(
            res.get("pnl_total") or 0.0, res.get("pnl_avg") or 0.0
        )
        if res.get("pnl_total") is not None
        else "PnL: N/A"
    )
    if res.get("rnorm100") is not None:
        print(
            "Returns: total={0:.2f}%, annualized={1:.2f}%".format(
                res.get("rtot100") or 0.0, res.get("rnorm100") or 0.0
            )
        )
    # 额外打印策略状态（如存在）
    if "last_ci_pvalue" in res:
        print(f"CI p-value (last): {res.get('last_ci_pvalue')}, cointegrated: {res.get('cointegrated')}")
    if "current_hedge" in res:
        print(f"Current hedge ratio: {res.get('current_hedge')}")


# ============ 通用回测主函数 ============
def run_backtest(
    data_or_tickers: List[Union[str, pd.DataFrame]],
    strategy_cls: Any,
    *,
    start: str = "2020-01-01",
    end: Optional[str] = None,
    cash: float = 10000.0,
    commission: float = 0.001,
    leverage: Optional[float] = None,      # NEW: enable >1x exposure
    shortcash: Optional[bool] = None,      # NEW: enable shorting if broker supports
    interest: Optional[float] = None,      # NEW: borrow cost (annual)
    interest_long: Optional[bool] = None,  # NEW: whether interest applies to long
    sizer: Optional[str] = "none",   # ← 改：默认不使用 sizer（策略内用目标权重）
    sizer_kwargs: Optional[Dict[str, Any]] = None,
    broker_kwargs: Optional[Dict[str, Any]] = None,
    add_analyzers_fn: Optional[Callable[[bt.Cerebro], None]] = add_default_analyzers,
    use_coc: bool = True,            # ← 新增：是否启用 Cheat-On-Close
    plot: bool = False,
    **strategy_kwargs,
) -> Dict[str, Any]:
    """
    通用回测入口：
    - data_or_tickers: ['MSFT','AAPL'] 或 [df1, df2, ...]
    - strategy_cls: 策略类（如 PairTrading），其参数从 **strategy_kwargs 传入
    """
    cerebro = bt.Cerebro(stdstats=True)

    # 数据源
    for f in make_feeds(data_or_tickers, start=start, end=end):
        cerebro.adddata(f)

    # 策略
    cerebro.addstrategy(strategy_cls, **strategy_kwargs)

    # 可选 sizer（注意：对 order_target_* 无效，仅对 buy/sell 有效）
    if sizer and sizer.lower() != "none":
        sizer_kwargs = sizer_kwargs or {}
        if sizer == "percent":
            if "percents" not in sizer_kwargs:
                sizer_kwargs["percents"] = 50
            cerebro.addsizer(bt.sizers.PercentSizer, **sizer_kwargs)
        elif sizer == "fixed":
            if "stake" not in sizer_kwargs:
                sizer_kwargs["stake"] = 10
            cerebro.addsizer(bt.sizers.FixedSize, **sizer_kwargs)
        else:
            raise ValueError("sizer must be 'percent' or 'fixed' or 'none'.")

    # 账户与成交设置
    cerebro.broker.setcash(cash)
    _sc_kwargs: Dict[str, Any] = dict(commission=commission)
    if leverage is not None:
        _sc_kwargs["leverage"] = float(leverage)
    if interest is not None:
        _sc_kwargs["interest"] = float(interest)
    if interest_long is not None:
        _sc_kwargs["interest_long"] = bool(interest_long)
    cerebro.broker.setcommission(**_sc_kwargs)
    if shortcash is not None and hasattr(cerebro.broker, "set_shortcash"):
        # Allow shorting (use short sale proceeds as cash) when requested and supported
        getattr(cerebro.broker, "set_shortcash")(bool(shortcash))
    if use_coc:
        cerebro.broker.set_coc(True)  # ← 启用 Cheat-On-Close，更贴近日线收盘信号成交
    if broker_kwargs:
        for k, v in broker_kwargs.items():
            setattr(cerebro.broker, k, v)

    # 分析器
    if add_analyzers_fn:
        add_default_analyzers(cerebro)

    # 运行
    results = cerebro.run()
    strat = results[0]

    # 收集结果（含策略状态）
    res = analyzers_to_dict(strat)

    if plot:
        cerebro.plot()

    return res


# ============ 示例入口 ============
if __name__ == "__main__":
    result = run_backtest(
        data_or_tickers=["YINN", "CHAU"],
        strategy_cls=PairTrading,
        start="2020-01-01",
        cash=10000,
        commission=0.001,
        sizer="none",                 # ← 建议关掉，避免误解
        use_coc=True,                 # ← 建议开
        # === 这些直接透传给策略 ===
        lookback=20, entry=2.0, exit=0.5,
        dynamic_hedge=True, hedge_lookback=90, hedge_freq=5,
        ci_test='eg', ci_lookback=150, ci_alpha=0.05, ci_freq=5, ci_confirm=2,
        breakdown_exit=True, cooldown_bars=20,
        gross_exposure=1.0,
    )
    pretty_print_result(result)
