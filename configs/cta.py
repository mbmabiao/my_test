# 配置集中管理
DATA_RAW_DIR = "data/raw"
DATA_PROCESSED_DIR = "data/processed"

# 默认标的（CSI300）
# Yahoo上CSI300指数常用 "000300.SS"（上证），若不可用可用ETF "510300.SS" 作为替代
DEFAULT_TICKERS = ["510300.SS"]  # 依次尝试
DEFAULT_START = "2010-01-01"