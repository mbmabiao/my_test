import os
import pandas as pd
from configs.cta import DATA_RAW_DIR, DATA_PROCESSED_DIR
from .stage1_core import compute_stage1_core
try:
    from factors.stage2_enhanced import compute_stage2_enhanced
    HAS_STAGE2 = True
except Exception:
    HAS_STAGE2 = False

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def read_price_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()
    # 标准列名
    cols = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=cols)
    return df

def build_factors_from_csv(csv_path: str, out_dir: str = DATA_PROCESSED_DIR, include_stage2: bool = True) -> str:
    ensure_dir(out_dir)
    df = read_price_csv(csv_path)

    # Stage1
    stage1 = compute_stage1_core(df)
    merged = df.join(stage1, how="left")

    # Stage2（可选）
    if include_stage2 and HAS_STAGE2:
        stage2 = compute_stage2_enhanced(df, stage1)
        merged = merged.join(stage2, how="left")
        tech_col = "TechScore_stage2"
    else:
        tech_col = "TechScore_core"

    # 统一输出一个“当前启用的技术分”别名，回测直接用这个列
    merged["TechScore_active"] = merged[tech_col]

    base = os.path.basename(csv_path).replace(".csv", "")
    out_path = os.path.join(out_dir, f"{base}_factors.csv")
    merged.to_csv(out_path, index=True)
    print(f"[factors] saved: {out_path} (rows={len(merged)}), active={tech_col}")
    return out_path

if __name__ == "__main__":
    # 默认处理 raw 目录下的第一个csv
    files = [f for f in os.listdir(DATA_RAW_DIR) if f.endswith(".csv")]
    if not files:
        raise RuntimeError("No CSV found in data/raw. Run download.py first.")
    csv_path = os.path.join(DATA_RAW_DIR, files[0])
    build_factors_from_csv(csv_path, include_stage2=True)
