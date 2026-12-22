#!/usr/bin/env bash
# Decision 22: the Tier B test run on this laptop (frozen prompt v3), all 6 jobs in order.
# Resumable: tierb.py skips ids already cached. Stops at the first failing job.
#   bash scripts/run_tierb_laptop.sh   (log: cache/tierb/run_laptop.log)
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
LOG=cache/tierb/run_laptop.log
mkdir -p cache/tierb
unload() { curl -s localhost:11434/api/generate -d "{\"model\": \"$1\", \"keep_alive\": 0}" > /dev/null; }
echo "=== start $(date '+%F %T') power $($PY -c 'from scripts.power_state import power_state; print(power_state())')" >> "$LOG"
for model in qwen2.5:3b-instruct qwen2.5:7b-instruct; do
  for cond in main noclarify unconstrained; do
    echo "--- $(date '+%F %T') $model $cond" >> "$LOG"
    PYTHONUNBUFFERED=1 $PY scripts/tierb.py run slurp --model "$model" --condition "$cond" >> "$LOG" 2>&1 || { echo "FAILED $model $cond" >> "$LOG"; exit 1; }
  done
  unload "$model"
done
echo "=== DONE $(date '+%F %T') power $($PY -c 'from scripts.power_state import power_state; print(power_state())')" >> "$LOG"
