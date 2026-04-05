backtrader/
├─ pyproject.toml           # 或 requirements.txt（建议用 uv/poetry 管理）
├─ configs/
│  ├─ settings.yaml         # 全局：时区、交易日历、费用、日志级别
│  ├─ broker.ib.yaml        # IBKR 账户/API、纸上/实盘开关
│  ├─ broker.tiger.yaml     # Tiger API（可选）
│  └─ strategy.pairs.yaml   # 策略参数（阈值、回看窗口、风控）
├─ data/
│  ├─ raw/                  # 原始拉取（CSV/JSON）
│  ├─ bronze/               # 轻清洗（Parquet，1:1 对标 symbol/interval）
│  └─ silver/               # 特征/信号落地（Parquet）
├─ research/                # 快速研究（vectorbt / Polars）
│  ├─ notebooks/
│  │  └─ 01_pairs_scan.ipynb
│  └─ vbt/
│     ├─ loaders.py         # yfinance/finnhub 拉数 + 缓存
│     ├─ factors.py         # 价差、zscore、半衰期等
│     └─ sweep_pairs.py     # 批量扫参，输出候选对与参数
├─ engine/                  # 回测与实盘“引擎侧”代码
│  ├─ backtest/             # Backtrader 封装（事件驱动）
│  │  ├─ strategies/
│  │  │  └─ pairs.py        # 与 research 同源的策略实现（事件驱动版）
│  │  ├─ datafeed_yf.py     # yfinance -> Backtrader DataFeed
│  │  ├─ commissions.py     # 佣金/滑点/借券费模型
│  │  └─ run_backtest.py    # 读取 YAML，产出报告
│  └─ live/
│     ├─ ib/
│     │  ├─ runner.py       # IBKR 纸上/实盘启动脚本
│     │  └─ config_map.py   # YAML -> IBKR API 参数映射
│     └─ tiger/             # 可选：Tiger 适配三件套
│        ├─ store.py        # 连接/订阅/共享队列
│        ├─ broker.py       # 下单/回报映射
│        └─ datafeed.py     # 行情 -> Backtrader
├─ core/                    # 与框架无关的“纯策略/数据”逻辑（可复用）
│  ├─ calendar.py           # 交易日历/时区统一
│  ├─ io_cache.py           # 本地缓存（Parquet，磁盘键值）
│  ├─ cost_models.py        # 统一的交易成本函数
│  ├─ pairs_logic.py        # 协整/对冲比/信号判定的“纯函数”
│  └─ risk.py               # 头寸限制、止损、熔断
├─ utils/
│  ├─ log.py                # loguru 包装
│  ├─ cfg.py                # pydantic 读取 YAML + 校验
│  └─ report.py             # quantstats/plotly 报告
├─ tests/                   # pytest（对 core/ 做单元测）
│  └─ test_pairs_logic.py
└─ cli.py                   # Typer 命令行统一入口