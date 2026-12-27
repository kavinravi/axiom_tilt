#!/bin/bash
# FinBERT continued-pretraining ablation (walk 1): text branch with the base checkpoint, then
# the same PPO config and a 2009 backtest. GPU for the embedding stage; the rest is CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/kavin-ravi/.pyenv/versions/3.12.3/bin/python3
L=experiments/runs/finbert_base; mkdir -p $L
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
$PY experiments/finbert_base_ablation.py extract embed aggregate pca ranker scoreboard compare > $L/pipeline.log 2>&1 || { echo "pipeline failed $(date)" >> $L/status.log; exit 1; }
echo "text branch done $(date)" >> $L/status.log
$PY experiments/run_all_walks.py experiments/configs/038_finbert_base_walk1.json 1 1 > $L/ppo_walk1.log 2>&1
$PY experiments/backtest_full_period.py experiments/configs/038_finbert_base_walk1.json > $L/backtest.log 2>&1
echo "ALL DONE $(date)" >> $L/status.log
