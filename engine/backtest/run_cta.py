from engine.backtest.download import download_to_csv
from factors.build_factors import build_factors_from_csv

if __name__ == "__main__":
    raw_csv_path = download_to_csv()           # 1) 下载并保存原始行情
    factors_csv_path = build_factors_from_csv(raw_csv_path)  # 2) 计算Stage1因子并保存
    print("[pipeline] DONE")