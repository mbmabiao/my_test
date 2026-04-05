# batch_backtest.py
import os, sys, json, time, itertools, argparse, datetime, io
from typing import Any, Dict, List, Tuple, Optional

import pandas as pd
import yaml
from contextlib import redirect_stdout, redirect_stderr, nullcontext

# ---- 导入你的通用回测与策略 ----
try:
    from bt_runner import run_backtest, load_df
except ImportError:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from bt_runner import run_backtest, load_df

from strategies.pairs_v2 import PairTrading


# ---------- 工具函数 ----------
def nowstamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_list(x):
    return x if isinstance(x, list) else [x]


def expand_grid(param_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """将 dict 的(标量或列表)展开为笛卡尔积的参数组合。"""
    if not param_dict:
        return [{}]
    keys = list(param_dict.keys())
    vals = [ensure_list(param_dict[k]) for k in keys]
    out = []
    for combo in itertools.product(*vals):
        out.append({k: v for k, v in zip(keys, combo)})
    return out


def _collect_universe_tickers(cfg_universe: Dict[str, Any]) -> List[str]:
    """从 universe 配置收集启用的 tickers（支持 legacy 与分组写法）"""
    if "groups" in cfg_universe and cfg_universe["groups"]:
        groups = cfg_universe["groups"]
        collected: List[str] = []
        if isinstance(groups, dict):
            for _name, g in groups.items():
                if not isinstance(g, dict):
                    continue
                if not bool(g.get("enabled", True)):
                    continue
                for t in g.get("tickers") or []:
                    collected.append(str(t))
        elif isinstance(groups, list):
            for g in groups:
                if not isinstance(g, dict):
                    continue
                if not bool(g.get("enabled", True)):
                    continue
                for t in g.get("tickers") or []:
                    collected.append(str(t))
        # 去重保序
        seen, ordered = set(), []
        for t in collected:
            if t not in seen:
                seen.add(t)
                ordered.append(t)
        return ordered
    return list(cfg_universe.get("tickers", []))


def make_combos(cfg_universe: Dict[str, Any]) -> List[List[str]]:
    """若给了 explicit_combos 则用之；否则从收集到的 tickers 按 combo_size 取组合。"""
    explicit = cfg_universe.get("explicit_combos") or []
    if explicit:
        return [list(c) for c in explicit]
    from itertools import combinations
    tickers = _collect_universe_tickers(cfg_universe)
    k = int(cfg_universe.get("combo_size", 2))
    return [list(c) for c in combinations(tickers, k)]


def preload_data(all_tickers: List[str], start: str, end: Optional[str]) -> Dict[str, pd.DataFrame]:
    """预下载并缓存每个 ticker 的 DataFrame。"""
    cache: Dict[str, pd.DataFrame] = {}
    for t in all_tickers:
        try:
            df = load_df(t, start=start, end=end)
            cache[t] = df
        except Exception as e:
            print(f"[WARN] Failed to load {t}: {e}")
    return cache


def _maybe_silence(silent: bool):
    """返回一个上下文：silent=True 时重定向到内存，否则 noop。"""
    if silent:
        return _RedirectBoth()
    return nullcontext()


class _RedirectBoth:
    """同时重定向 stdout/stderr 到内存缓冲，离开上下文后自动丢弃。"""
    def __enter__(self):
        self._buf_out = io.StringIO()
        self._buf_err = io.StringIO()
        self._ctx_out = redirect_stdout(self._buf_out)
        self._ctx_err = redirect_stderr(self._buf_err)
        self._ctx_out.__enter__()
        self._ctx_err.__enter__()
        return self
    def __exit__(self, exc_type, exc, tb):
        try:
            self._ctx_err.__exit__(exc_type, exc, tb)
            self._ctx_out.__exit__(exc_type, exc, tb)
        finally:
            self._buf_out.close()
            self._buf_err.close()


# ---------- 关键新增：根据策略参数估算 warm-up bars ----------
CANDIDATE_WARMUP_KEYS = [
    # 常见命名（配对/均值回归/协整筛选）
    "long_lookback_bars", "mid_lookback_bars", "short_window_bars",
    "lookback_bars", "warmup_bars", "bars", "window", "window_bars",
    # 常见均线窗口
    "ma_long", "ma_short",
]

def _as_int(x) -> Optional[int]:
    try:
        v = int(float(x))
        return v if v >= 0 else None
    except Exception:
        return None

def estimate_warmup_bars_from_params(params: Dict[str, Any]) -> int:
    """从一个参数组合中估算所需 warm-up bars（取候选键的最大值）。"""
    found: List[int] = []
    for k in CANDIDATE_WARMUP_KEYS:
        if k in params:
            v = _as_int(params[k])
            if v is not None:
                found.append(v)
    # 如果没找到，给个保守缺省（1 年交易日）
    return max(found) if found else 252


def estimate_global_warmup_bars(param_grid: List[Dict[str, Any]]) -> int:
    """从整个参数网格估算一个全局 warm-up 需求（取所有组合的最大值）。"""
    if not param_grid:
        return 252
    return max(estimate_warmup_bars_from_params(p) for p in param_grid)


def compute_data_start(trade_start: str, need_bars: int, ratio: float, pad_days: int) -> str:
    """
    根据交易起点、所需 warm-up bars、交易日->日历天换算和额外冗余天数，计算下载起点。
    """
    start_ts = pd.to_datetime(trade_start).normalize()
    # 交易日→日历天粗略换算（默认 1.7），再加少量冗余（默认 30 天）
    back_days = int(need_bars * ratio) + int(pad_days)
    data_start_ts = start_ts - pd.Timedelta(days=back_days)
    return data_start_ts.date().isoformat()


def safe_run_one(
    combo: List[str],
    params: Dict[str, Any],
    df_cache: Dict[str, pd.DataFrame],
    common_kwargs: Dict[str, Any],
    silence_strategy_logs: bool = True,
) -> Optional[Dict[str, Any]]:
    """封装 run_backtest，支持静默策略日志；出错不断任务，仅返回 None。"""
    try:
        dfs = []
        for t in combo:
            if t not in df_cache:
                print(f"[WARN] Missing data for {t}, skip combo {combo}")
                return None
            dfs.append(df_cache[t])

        with _maybe_silence(silence_strategy_logs):
            res = run_backtest(
                data_or_tickers=dfs,        # 传 DataFrame，避免重复下载
                strategy_cls=PairTrading,   # 如需换策略，这里改类即可
                **common_kwargs,            # runner 层参数（含 start/end）
                **params,                   # 透传给策略
            )

        flat_params = {f"param_{k}": v for k, v in params.items()}
        out = {
            "combo": "-".join(combo),
            "tickers": combo,
            **flat_params,
            **res,
        }
        return out
    except Exception as e:
        print(f"[ERROR] run failed for combo={combo}, params={params} -> {e}")
        return None


def apply_filters(df: pd.DataFrame, filt_cfg: Dict[str, Any]) -> pd.DataFrame:
    df2 = df.copy()
    for col in ["trades_total", "max_drawdown_pct", "sharpe_a"]:
        if col in df2.columns:
            df2[col] = pd.to_numeric(df2[col], errors="coerce")

    if filt_cfg:
        v = filt_cfg.get("min_trades")
        if v is not None and "trades_total" in df2.columns:
            df2 = df2[df2["trades_total"] >= v]
        v = filt_cfg.get("min_sharpe")
        if v is not None and "sharpe_a" in df2.columns:
            df2 = df2[df2["sharpe_a"] >= v]
        v = filt_cfg.get("max_drawdown_pct")
        if v is not None and "max_drawdown_pct" in df2.columns:
            df2 = df2[df2["max_drawdown_pct"] <= v]
        if filt_cfg.get("require_cointegration", False) and "cointegrated" in df2.columns:
            df2 = df2[df2["cointegrated"] == True]
    return df2


def summarize_best_per_combo(df: pd.DataFrame, order_by: List[str]) -> pd.DataFrame:
    if df.empty:
        return df
    order_by = [c for c in order_by if c in df.columns] or ["sharpe_a"]
    df_sorted = df.sort_values(by=order_by, ascending=[False] * len(order_by))
    best = df_sorted.groupby("combo", as_index=False).head(1)
    return best.reset_index(drop=True)


def write_report(df_all: pd.DataFrame, df_sorted: pd.DataFrame, cfg: Dict[str, Any], outdir: str):
    ts = nowstamp()
    os.makedirs(outdir, exist_ok=True)
    md_path = os.path.join(outdir, f"report_{ts}.md")
    html_path = os.path.join(outdir, f"report_{ts}.html")
    csv_path = os.path.join(outdir, f"raw_{ts}.csv")

    out_cfg = cfg.get("output", {})
    if out_cfg.get("save_raw_csv", True):
        df_all.to_csv(csv_path, index=False)

    # Markdown
    if out_cfg.get("save_markdown", True):
        lines = []
        lines.append(f"# Batch Backtest Report ({ts})")
        lines.append("")
        lines.append("## Summary")
        lines.append(f"- Total runs: **{len(df_all)}**")
        lines.append(f"- Unique combos: **{df_all['combo'].nunique() if not df_all.empty else 0}**")
        lines.append("")
        lines.append("## All Results (sorted)")
        show_cols = [c for c in [
            "combo", "sharpe_a", "rnorm100", "rtot100",
            "max_drawdown_pct", "trades_total", "wins", "losses",
            "pnl_total", "last_ci_pvalue", "cointegrated", "current_alpha", "current_hedge"
        ] if c in df_sorted.columns]
        if not df_sorted.empty and show_cols:
            lines.append(df_sorted[show_cols].to_markdown(index=False))
        else:
            lines.append("_No results._")
        lines.append("")
        lines.append("## Config")
        lines.append("```yaml")
        lines.append(yaml.safe_dump(cfg, allow_unicode=True))
        lines.append("```")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[OK] Markdown report -> {md_path}")

    # HTML
    if out_cfg.get("save_html", True):
        try:
            show_cols = [c for c in [
                "combo", "sharpe_a", "rnorm100",
                "max_drawdown_pct", "trades_total", "wins", "losses",
                "pnl_total", "last_ci_pvalue", "cointegrated", "current_alpha", "current_hedge"
            ] if c in df_sorted.columns]
            html = [
                f"<h1>Batch Backtest Report ({ts})</h1>",
                f"<p>Total runs: <b>{len(df_all)}</b> | Unique combos: <b>{df_all['combo'].nunique() if not df_all.empty else 0}</b></p>",
                "<h2>All Results (sorted)</h2>",
                (df_sorted[show_cols].to_html(index=False) if not df_sorted.empty and show_cols else "<i>No results.</i>"),
                "<h2>Raw Config</h2>",
                f"<pre>{yaml.safe_dump(cfg, allow_unicode=True)}</pre>",
            ]
            with open(html_path, "w", encoding="utf-8") as f:
                f.write("\n".join(html))
            print(f"[OK] HTML report -> {html_path}")
        except Exception as e:
            print(f"[WARN] HTML report failed: {e}")

    print(f"[OK] Raw CSV -> {csv_path}")


# ----------- 进度工具 -----------
def _fmt_time(s: float) -> str:
    if s < 60:
        return f"{s:.1f}s"
    m, sec = divmod(int(s), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}h{m:02d}m{sec:02d}s"
    return f"{m:d}m{sec:02d}s"


def _print_progress(done: int, total: int, t0: float, prefix: str = "[PROGRESS]"):
    elapsed = time.time() - t0
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 1e-9 else float("inf")
    pct = 100.0 * done / max(total, 1)
    eta_s = _fmt_time(eta) if eta != float("inf") else "∞"
    print(f"{prefix} {done}/{total}  ({pct:5.1f}%)  elapsed={_fmt_time(elapsed)}  eta={eta_s}")


def main():
    parser = argparse.ArgumentParser(description="Batch backtest driver")
    default_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "configs", "pairs_backtest.yaml"))
    parser.add_argument("--config", type=str, default=default_cfg, help="Path to YAML config (default: configs/pairs_backtest.yaml at project root)")
    parser.add_argument("--workers", type=int, default=0, help="Parallel workers (0=serial)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # === 关键：严格定义 start 为“开始交易的日期” ===
    trade_start = cfg.get("start", "2020-01-01")    # 开始交易/统计
    end = cfg.get("end", None)

    # 组合与参数网格
    pool_cfg = (cfg.get("pool") or {})
    pool_current_csv = pool_cfg.get("current_csv")
    use_current_csv = bool(pool_cfg.get("use_current_csv", False))
    if use_current_csv:
        if not (pool_current_csv and os.path.exists(pool_current_csv)):
            raise FileNotFoundError(f"pool.use_current_csv=True but CSV not found: {pool_current_csv}")
        df_pool = pd.read_csv(pool_current_csv)
        combos = [[str(r["stock1"]), str(r["stock2"])] for _, r in df_pool.iterrows()]
        print(f"[INFO] Using {len(combos)} combos from CSV: {pool_current_csv}")
    else:
        if "universe" not in cfg:
            raise KeyError("Missing 'universe' in config when pool.use_current_csv=False")
        combos = make_combos(cfg["universe"])
        print(f"[INFO] Using {len(combos)} combos from YAML universe")

    # 策略参数网格
    strat_cfg = cfg.get("strategy", {}) or {}
    param_grid = expand_grid(strat_cfg.get("params", {}))

    # === 计算全局 warm-up bars，并据此反推 data_start（下载起点） ===
    need_bars = estimate_global_warmup_bars(param_grid)
    ratio = float(cfg.get("data_trading_to_calendar_ratio", 1.7))  # 可在 YAML 覆盖
    pad_days = int(cfg.get("data_extra_pad_days", 30))             # 可在 YAML 覆盖
    data_start = compute_data_start(trade_start, need_bars, ratio, pad_days)

    # 预加载数据：用 data_start（用于 warm-up），end 为下载截止
    tickers_needed = sorted({t for combo in combos for t in combo})
    print(f"[INFO] Preloading {len(tickers_needed)} tickers (data_start={data_start}, trade_start={trade_start}, end={end}) ...")
    df_cache = preload_data(tickers_needed, start=data_start, end=end)

    # runner 层通用参数（非策略参数） —— 回测严格从 trade_start 开始
    use_coc = bool(cfg.get("use_coc", True))
    #sizer = cfg.get("sizer", "none")
    #sizer_kwargs = cfg.get("sizer_kwargs", {}) or {}
    common_kwargs = dict(
        start=trade_start,  # 开始交易/统计的日期
        end=end,
        cash=cfg.get("cash", 10000.0),
        commission=cfg.get("commission", 0.001),
        #sizer=sizer,
        #sizer_kwargs=sizer_kwargs,
        use_coc=use_coc,   # 若 bt_runner 不支持，请删掉这一行
        plot=False,
    )

    # 生成任务
    tasks: List[Tuple[List[str], Dict[str, Any]]] = []
    for combo in combos:
        for p in param_grid:
            tasks.append((combo, p))

    total_tasks = len(tasks)
    print(f"[INFO] Total tasks: {total_tasks}  (combos={len(combos)}, param combos={len(param_grid)})")

    # 执行任务
    t0 = time.time()
    results: List[Dict[str, Any]] = []
    done = 0

    if args.workers and args.workers > 1:
        # 并行（注意 yfinance 频控；Windows 用 "spawn"）
        import multiprocessing as mp
        ctx = mp.get_context("spawn")

        def _run(task):
            combo, p = task
            return safe_run_one(combo, p, df_cache, common_kwargs, silence_strategy_logs=bool((cfg.get("logging", {}) or {}).get("silence_strategy_logs", True)))

        with ctx.Pool(processes=args.workers) as pool:
            for out in pool.imap_unordered(_run, tasks):
                done += 1
                if out is not None:
                    results.append(out)
                if bool((cfg.get("progress", {}) or {}).get("show_progress", True)) and (done % max(1, int((cfg.get("progress", {}) or {}).get("print_every", 10))) == 0 or done == total_tasks):
                    _print_progress(done, total_tasks, t0)
    else:
        silence_strategy_logs = bool((cfg.get("logging", {}) or {}).get("silence_strategy_logs", True))
        show_progress = bool((cfg.get("progress", {}) or {}).get("show_progress", True))
        progress_every = int((cfg.get("progress", {}) or {}).get("print_every", 10))
        for i, (combo, p) in enumerate(tasks, 1):
            out = safe_run_one(combo, p, df_cache, common_kwargs, silence_strategy_logs)
            if out is not None:
                results.append(out)
            if show_progress and (i % max(1, progress_every) == 0 or i == total_tasks):
                _print_progress(i, total_tasks, t0)

    elapsed = time.time() - t0
    print(f"[INFO] Finished. Success={len(results)}/{total_tasks}  in {_fmt_time(elapsed)}")

    # 汇总并仅按 order_by 排序（不做过滤，列出全部）
    df_all = pd.DataFrame(results)
    selection_cfg = cfg.get("selection", {}) or {}
    order_by = selection_cfg.get("order_by", ["sharpe_a"])  # 默认按 sharpe_a
    # 转为数值以确保正确排序
    for c in order_by:
        if c in df_all.columns:
            df_all[c] = pd.to_numeric(df_all[c], errors="coerce")
    order_by_existing = [c for c in order_by if c in df_all.columns]
    if order_by_existing:
        df_sorted = df_all.sort_values(by=order_by_existing, ascending=[False] * len(order_by_existing)).reset_index(drop=True)
    else:
        df_sorted = df_all.reset_index(drop=True)

    # 输出
    outdir_root = cfg.get("output", {}).get("outdir", "outputs")
    outdir = os.path.join(outdir_root, nowstamp())
    os.makedirs(outdir, exist_ok=True)

    write_report(df_all, df_sorted, cfg, outdir)

    # 终端小结
    show_cols = [c for c in [
        "combo", "sharpe_a", "rnorm100",
        "max_drawdown_pct", "trades_total", "pnl_total",
        "last_ci_pvalue", "cointegrated", "current_alpha", "current_hedge"
    ] if c in df_sorted.columns]
    if not df_sorted.empty:
        print("\n=== All Results (sorted) ===")
        if show_cols:
            print(df_sorted[show_cols].to_string(index=False))
        else:
            print(df_sorted.to_string(index=False))
    else:
        print("\n[INFO] No results.")


if __name__ == "__main__":
    main()
