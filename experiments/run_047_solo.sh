#!/bin/bash
# Train 17 walks of config 047_ppo_tilt_ep104_cap10_downside SOLO (1 at a time).
# Solo to keep CPU usage at ~50% so games don't lag.
# ETA: ~12-20 min per walk × 17 = ~3.5-5.5h.
set -uo pipefail
cd "$(dirname "$0")/.."

CFG=experiments/configs/047_ppo_tilt_ep104_cap10_downside.json
PY=/home/kavin-ravi/.pyenv/versions/3.12.3/bin/python3
LOG=experiments/runs/047_solo.log

START=$(date +%s)
$PY experiments/run_all_walks.py "$CFG" 1 17 > "$LOG" 2>&1
RC=$?
END=$(date +%s)
echo "047 all walks done in $(( (END - START) / 60 )) min, rc=$RC" >> "$LOG"
