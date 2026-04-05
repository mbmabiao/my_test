#!/bin/bash


python ran/xgb.py \
  --csv "data/processed/510300_SS_factors.csv" \
  --start_date 2021-01-01 \
  --end_date 2025-11-20 \
  --train_span_days 400 \
  --use_span_days 90 \
  --horizon 9