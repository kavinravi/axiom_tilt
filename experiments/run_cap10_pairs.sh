#!/bin/bash
# Run 16 walks of config 046_ppo_tilt_ep104_cap10 in pairs of 2 (parallel within pair).
# Total wall clock: ~1.6h (8 pairs * ~12 min each).
#
# Outputs to artifacts/rl_046_cap10/walk-NNN/cost-005bps/.
# Pair n trains walks (2n-1) and (2n) in parallel.
set -uo pipefail

cd "$(dirname "$0")/.."

CFG=experiments/configs/046_ppo_tilt_ep104_cap10.json
PY=/home/kavin-ravi/.pyenv/versions/3.12.3/bin/python3
LOG_DIR=experiments/runs/046_pairs_logs
mkdir -p "$LOG_DIR"

START_TS=$(date +%s)

for pair in 1 3 5 7 9 11 13 15; do
  partner=$((pair + 1))
  echo "=== PAIR ${pair}+${partner} start $(date) ==="
  $PY experiments/run_all_walks.py "$CFG" "$pair" "$pair" \
    > "$LOG_DIR/walk-$(printf %03d $pair).log" 2>&1 &
  pidA=$!
  $PY experiments/run_all_walks.py "$CFG" "$partner" "$partner" \
    > "$LOG_DIR/walk-$(printf %03d $partner).log" 2>&1 &
  pidB=$!
  wait $pidA
  rcA=$?
  wait $pidB
  rcB=$?
  echo "=== PAIR ${pair}+${partner} done $(date) rcA=$rcA rcB=$rcB ==="
  if [ $rcA -ne 0 ] || [ $rcB -ne 0 ]; then
    echo "PAIR ${pair}+${partner} FAILED; halting."
    exit 1
  fi
done

END_TS=$(date +%s)
echo "=== ALL 16 WALKS DONE in $(( (END_TS - START_TS) / 60 )) min ==="
