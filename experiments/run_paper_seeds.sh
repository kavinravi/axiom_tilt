#!/bin/bash
# Paper revision runs (v2, after the import-path fix): backtest seed 42 with walk 17 in place;
# train seeds 43 and 44 for walks 1-17 across three processes; backtest each seed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/kavin-ravi/.pyenv/versions/3.12.3/bin/python3
L=experiments/runs/paper_seeds; mkdir -p $L
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
$PY experiments/backtest_full_period.py experiments/configs/038_ppo_tilt_ep104_seed42.json > $L/seed42_backtest.log 2>&1
echo "seed42 done $(date)" >> $L/status.log
$PY experiments/run_all_walks.py experiments/configs/038_ppo_tilt_ep104_seed43.json 1 9  > $L/seed43_train_a.log 2>&1 &
$PY experiments/run_all_walks.py experiments/configs/038_ppo_tilt_ep104_seed43.json 10 17 > $L/seed43_train_b.log 2>&1 &
$PY experiments/run_all_walks.py experiments/configs/038_ppo_tilt_ep104_seed44.json 1 17 > $L/seed44_train.log 2>&1 &
wait
$PY experiments/backtest_full_period.py experiments/configs/038_ppo_tilt_ep104_seed43.json > $L/seed43_backtest.log 2>&1
echo "seed43 done $(date)" >> $L/status.log
$PY experiments/backtest_full_period.py experiments/configs/038_ppo_tilt_ep104_seed44.json > $L/seed44_backtest.log 2>&1
echo "seed44 done $(date)" >> $L/status.log
echo "ALL DONE $(date)" >> $L/status.log
