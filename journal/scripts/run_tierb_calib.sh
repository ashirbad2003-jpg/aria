#!/usr/bin/env bash
# E4 option 2 (29 Sep): frozen Tier B (prompt v3, main condition) on the 600-clip CALIBRATION sample, both models.
# Used only to choose the system-level tau (scripts/e4_system_tau.py). Resumable (cached ids are skipped).
#   bash scripts/run_tierb_calib.sh   (log: cache/tierb/run_calib.log)
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
LOG=cache/tierb/run_calib.log
unload() { curl -s localhost:11434/api/generate -d "{\"model\": \"$1\", \"keep_alive\": 0}" > /dev/null; }
echo "=== start $(date '+%F %T') power $($PY -c 'from scripts.power_state import power_state; print(power_state())')" >> "$LOG"
for model in qwen2.5:3b-instruct qwen2.5:7b-instruct; do
  echo "--- $(date '+%F %T') $model calib main" >> "$LOG"
  PYTHONUNBUFFERED=1 $PY scripts/tierb.py run slurp --split calib --model "$model" --condition main >> "$LOG" 2>&1 || { echo "FAILED $model" >> "$LOG"; exit 1; }
  unload "$model"
done
echo "=== DONE $(date '+%F %T') power $($PY -c 'from scripts.power_state import power_state; print(power_state())')" >> "$LOG"
