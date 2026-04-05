# train_xgb_rolling.py — rolling-window XGBoost classifier for T→T+H (+/-) with configurable train/use windows
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, __version__ as xgb_ver
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score,
    confusion_matrix, classification_report
)

PRICE_COLS = ["Adj Close", "Close", "Open", "High", "Low"]
DROP_NON_FEATURE = {
    "Date", "px", "ret", "bh_nav", "cum_nav", "strat_ret", "fee", "pos_target"
}

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # detect date column
    date_col = None
    for cand in ["Date", "date", "trade_date", "datetime", "time"]:
        if cand in df.columns:
            date_col = cand
            break
    if date_col is None:
        raise ValueError("No date-like column found (expect Date/date/trade_date/datetime/time).")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.sort_values(date_col).set_index(date_col)
    return df

def pick_price_col(df: pd.DataFrame) -> str:
    if "Adj Close" in df.columns:
        return "Adj Close"
    if "Close" in df.columns:
        return "Close"
    close_like = [c for c in df.columns if "close" in c.lower()]
    if close_like:
        return close_like[0]
    raise ValueError("No price column found (Adj Close/Close).")

def make_labels_and_returns(df: pd.DataFrame, px_col: str, horizon: int):
    """Return label y, forward log return, forward pct, px_t, px_t_plus_h."""
    px_t = df[px_col]
    px_t_plus_h = px_t.shift(-horizon)
    fwd_log_ret = np.log(px_t_plus_h) - np.log(px_t)
    fwd_ret_pct = np.exp(fwd_log_ret) - 1.0
    y = (fwd_log_ret > 0).astype(int)
    out = pd.DataFrame({
        "y": y,
        "fwd_log_ret": fwd_log_ret,
        "fwd_ret_pct": fwd_ret_pct,
        "px_t": px_t,
        "px_t_plus_h": px_t_plus_h
    })
    return out

def select_features(df: pd.DataFrame, extra_drop=None) -> pd.DataFrame:
    extra_drop = set(extra_drop or [])
    drop_cols = set(PRICE_COLS) | DROP_NON_FEATURE | extra_drop
    X = df.select_dtypes(include=[np.number]).copy()
    # drop constants / obvious non-features / inf
    nunique = X.nunique(dropna=True)
    const_cols = nunique[nunique <= 1].index.tolist()
    X = X.drop(columns=[c for c in drop_cols if c in X.columns], errors="ignore")
    X = X.drop(columns=const_cols, errors="ignore")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X

def main():
    ap = argparse.ArgumentParser(
        description="Rolling-window XGBoost to classify T→T+H direction (+/-)."
    )
    ap.add_argument("--csv", type=str, required=True, help="Path to *_factors.csv")
    ap.add_argument("--horizon", type=int, default=5, help="Forecast horizon in trading days (default=5)")
    ap.add_argument("--start_date", type=str, default="", help="Backtest start date, e.g. 2010-12-01. Empty = use earliest in data.")
    ap.add_argument("--end_date", type=str, default="", help="Backtest end date (inclusive). Empty = use latest in data.")
    ap.add_argument("--train_span_days", type=int, default=3*365, help="Training+validation window length in days (calendar).")
    ap.add_argument("--use_span_days", type=int, default=90, help="Model usage period (test span) length in days (calendar).")
    ap.add_argument("--threshold", type=float, default=0.5, help="Decision threshold on P(up) (default=0.5)")
    ap.add_argument("--model_out", type=str, default="models/xgb_direction_win.json",
                    help="Model path template; '_win{k}' will be inserted before suffix.")
    ap.add_argument("--pred_out", type=str, default="outputs/preds_direction_rolling.csv")
    ap.add_argument("--imp_out", type=str, default="outputs/feature_importance_rolling.csv")
    ap.add_argument("--trainval_out", type=str, default="outputs/trainval_frame_rolling.csv",
                    help="Export training+validation frame with 'split' and 'window_id' columns")
    ap.add_argument("--params", type=str, default="", help="JSON string to override XGB params")
    ap.add_argument("--drop_active", action="store_true",
                    help="If set, drop TechScore_active from features.")
    args = ap.parse_args()

    # ensure dirs
    for p in [args.model_out, args.pred_out, args.imp_out, args.trainval_out]:
        Path(p).parent.mkdir(parents=True, exist_ok=True)

    # 1) load & labels/returns
    raw_df = load_data(args.csv)

    # restrict by date range
    idx_min, idx_max = raw_df.index.min(), raw_df.index.max()
    if args.start_date:
        start_dt = pd.to_datetime(args.start_date)
    else:
        start_dt = idx_min
    if args.end_date:
        end_dt = pd.to_datetime(args.end_date)
    else:
        end_dt = idx_max

    if start_dt < idx_min:
        start_dt = idx_min
    if end_dt > idx_max:
        end_dt = idx_max

    df = raw_df.loc[start_dt:end_dt].copy()
    if len(df) < 300:
        raise ValueError(f"Too few rows in selected date range [{start_dt} ~ {end_dt}]: {len(df)}.")

    px_col = pick_price_col(df)
    lbl = make_labels_and_returns(df, px_col, args.horizon)  # y, fwd_log_ret, fwd_ret_pct, px_t, px_t_plus_h

    # 2) features
    extra_drop = {"TechScore_active"} if args.drop_active else set()
    X_all = select_features(df, extra_drop=extra_drop)
    X_all = X_all[~X_all.index.duplicated(keep="first")].sort_index()

    # 3) merge & clean (global frame)
    data = X_all.merge(lbl, left_index=True, right_index=True, how="inner")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(axis=0)

    if len(data) < 300:
        raise ValueError(f"Too few rows after cleaning in selected date range: {len(data)}. Need ~300+.")

    feat_cols = [c for c in data.columns if c not in {"y","fwd_log_ret","fwd_ret_pct","px_t","px_t_plus_h"}]

    # prepare containers for rolling results
    all_preds = []
    all_fi = []
    all_trainval = []

    train_span = pd.Timedelta(days=args.train_span_days)
    use_span = pd.Timedelta(days=args.use_span_days)

    global_start = data.index.min()
    global_end = data.index.max()

    # initial train start so that first train window ends at start_date + train_span
    current_train_start = max(global_start, start_dt)
    current_train_end = current_train_start + train_span

    window_id = 0

    # 可以按需调整门槛（最小训练样本、最小测试样本）
    MIN_TRAIN = 150
    MIN_TEST = 15

    while True:
        # define train/test (use) windows in calendar time
        train_start = current_train_start
        train_end = current_train_end
        test_start = train_end
        test_end = test_start + use_span

        # clip to global/backtest end
        if test_start >= end_dt:
            break
        if train_start >= end_dt:
            break

        # ensure windows within data range
        train_start = max(train_start, global_start)
        train_end = min(train_end, global_end)
        test_start = max(test_start, global_start)
        test_end = min(test_end, global_end)

        # build masks
        train_mask = (data.index >= train_start) & (data.index < train_end)
        test_mask = (data.index >= test_start) & (data.index < test_end)

        X_train = data.loc[train_mask, feat_cols]
        y_train = data.loc[train_mask, "y"]
        X_test = data.loc[test_mask, feat_cols]
        y_test = data.loc[test_mask, "y"]

        n_train, n_test = len(X_train), len(X_test)
        if n_train < MIN_TRAIN or n_test < MIN_TEST:
            print(f"[skip] window {window_id} train={n_train}, test={n_test}, "
                  f"train_span={train_start.date()}~{train_end.date()}, "
                  f"test_span={test_start.date()}~{test_end.date()}")
            # move window forward and continue
            current_train_start = current_train_start + use_span
            current_train_end = current_train_start + train_span
            if current_train_start >= end_dt:
                break
            window_id += 1
            continue

        # split early stopping slice inside training set
        split_es = max(int(len(X_train) * 0.8), 50)
        if split_es >= len(X_train):
            split_es = int(len(X_train) * 0.7)
        X_tr, X_es = X_train.iloc[:split_es], X_train.iloc[split_es:]
        y_tr, y_es = y_train.iloc[:split_es], y_train.iloc[split_es:]

        # === export train+val frame for this window ===
        tv_train = X_tr.copy()
        tv_train["y"] = y_tr.values
        tv_train["split"] = "train"
        tv_train["window_id"] = window_id
        tv_train = tv_train.join(data.loc[X_tr.index, ["fwd_log_ret","fwd_ret_pct","px_t","px_t_plus_h"]])

        tv_val = X_es.copy()
        tv_val["y"] = y_es.values
        tv_val["split"] = "val"
        tv_val["window_id"] = window_id
        tv_val = tv_val.join(data.loc[X_es.index, ["fwd_log_ret","fwd_ret_pct","px_t","px_t_plus_h"]])

        all_trainval.append(tv_train)
        all_trainval.append(tv_val)

        # 5) class imbalance
        pos = int(y_tr.sum()); neg = int(len(y_tr) - pos)
        if pos == 0 or neg == 0:
            print(f"[skip] window {window_id} only one class in train (pos={pos}, neg={neg})")
            current_train_start = current_train_start + use_span
            current_train_end = current_train_start + train_span
            window_id += 1
            if current_train_start >= end_dt:
                break
            continue

        spw = float(neg) / float(pos)

        # 6) model params
        xgb_params = dict(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            min_child_weight=1.0,
            random_state=42,
            objective="binary:logistic",
            tree_method="hist",
            n_jobs=0,
            scale_pos_weight=spw,
            eval_metric="auc",
        )
        if args.params:
            try:
                user = json.loads(args.params)
                xgb_params.update(user)
            except Exception as e:
                print("[WARN] Failed to parse --params JSON, using defaults. Error:", e)

        model = XGBClassifier(**xgb_params)

        # 7) early stopping (version-compatible)
        used_mode = None
        try:
            from xgboost.callback import EarlyStopping
            es_cb = EarlyStopping(rounds=50, metric_name="auc", save_best=True)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_es, y_es)],
                callbacks=[es_cb],
                verbose=False
            )
            used_mode = "callbacks"
        except TypeError:
            try:
                model.fit(
                    X_tr, y_tr,
                    eval_set=[(X_es, y_es)],
                    eval_metric="auc",
                    early_stopping_rounds=50,
                    verbose=False
                )
                used_mode = "early_stopping_rounds"
            except TypeError:
                model.fit(X_tr, y_tr, verbose=False)
                used_mode = "no_early_stopping"

        print(f"\n=== WINDOW {window_id} ===")
        print(f"Train: {train_start.date()} ~ {train_end.date()}  (n={n_train})")
        print(f"Test : {test_start.date()} ~ {test_end.date()}  (n={n_test})")
        print(f"[xgb] version={xgb_ver}, early-stopping mode used: {used_mode}")

        # 8) test evaluation
        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= args.threshold).astype(int)

        acc = accuracy_score(y_test, y_pred)
        try:
            auc = roc_auc_score(y_test, proba)
        except Exception:
            auc = float("nan")

        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        print("=== TEST METRICS ===")
        print(f"Accuracy : {acc:.4f}")
        print(f"ROC-AUC  : {auc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")
        print("Confusion matrix:\n", cm)
        print("\nClassification report:\n", classification_report(y_test, y_pred, digits=4, zero_division=0))

        # 9) save predictions for this window
        test_meta = data.loc[X_test.index, ["fwd_log_ret","fwd_ret_pct","px_t","px_t_plus_h"]]
        out_pred_win = pd.DataFrame({
            "date": X_test.index,
            "y_true": y_test.values,
            "proba_up": proba,
            "y_pred": y_pred,
            "window_id": window_id,
        }, index=test_meta.index).join(test_meta)
        all_preds.append(out_pred_win)

        # 10) feature importance
        fi = pd.DataFrame({
            "feature": feat_cols,
            "importance_gain": model.feature_importances_,
            "window_id": window_id,
        }).sort_values("importance_gain", ascending=False)
        all_fi.append(fi)
        print("\nTop-10 features (this window):\n", fi.head(10).to_string(index=False))

        # 11) save model for this window (insert _win{k} before suffix)
        model_path = args.model_out
        p = Path(model_path)
        stem = p.stem
        suffix = p.suffix or ".json"
        model_path_win = p.with_name(f"{stem}_win{window_id}{suffix}")
        model.save_model(model_path_win)
        print(f"[saved] model -> {model_path_win}")

        # move window forward
        current_train_start = current_train_start + use_span
        current_train_end = current_train_start + train_span
        window_id += 1

        if current_train_start >= end_dt:
            break

    if not all_preds:
        raise RuntimeError("No valid rolling windows produced predictions. Try adjusting train_span_days/use_span_days/date range.")

    # === 12) concat & save global outputs ===
    preds_df = pd.concat(all_preds).sort_index()
    preds_df.to_csv(args.pred_out, index=True)
    print(f"\n[rolling] saved predictions -> {args.pred_out} (rows={len(preds_df)})")

    fi_df = pd.concat(all_fi, axis=0)
    fi_df.to_csv(args.imp_out, index=False)
    print(f"[rolling] saved feature importance -> {args.imp_out} (rows={len(fi_df)})")

    tv_df = pd.concat(all_trainval, axis=0)
    tv_df.to_csv(args.trainval_out, index=True)
    print(f"[rolling] saved train+val frame -> {args.trainval_out} (rows={len(tv_df)})")

    # === 13) GLOBAL METRICS OVER ALL TEST WINDOWS ===
    y_true_all = preds_df["y_true"].values
    y_pred_all = preds_df["y_pred"].values
    proba_all = preds_df["proba_up"].values

    acc_all = accuracy_score(y_true_all, y_pred_all)
    try:
        auc_all = roc_auc_score(y_true_all, proba_all)
    except Exception:
        auc_all = float("nan")
    prec_all = precision_score(y_true_all, y_pred_all, zero_division=0)
    rec_all = recall_score(y_true_all, y_pred_all, zero_division=0)
    f1_all = f1_score(y_true_all, y_pred_all)
    cm_all = confusion_matrix(y_true_all, y_pred_all)

    print("\n=== GLOBAL METRICS (ALL ROLLING TEST SAMPLES) ===")
    print(f"Accuracy : {acc_all:.4f}")
    print(f"ROC-AUC  : {auc_all:.4f}")
    print(f"Precision: {prec_all:.4f}")
    print(f"Recall   : {rec_all:.4f}")
    print(f"F1-score : {f1_all:.4f}")
    print("Confusion matrix:\n", cm_all)
    print("\nGlobal classification report:\n",
          classification_report(y_true_all, y_pred_all, digits=4, zero_division=0))

    # === 14) GLOBAL MEAN FEATURE IMPORTANCE ===
    fi_mean = (
        fi_df.groupby("feature")["importance_gain"]
        .mean()
        .sort_values(ascending=False)
    )
    print("\n=== GLOBAL MEAN FEATURE IMPORTANCE (ALL WINDOWS) ===")
    print(fi_mean.head(20).to_string())

if __name__ == "__main__":
    main()
