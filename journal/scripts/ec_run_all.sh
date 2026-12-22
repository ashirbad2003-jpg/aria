#!/usr/bin/env bash
# E-C: the unchanged Paper 3 analysis steps on the large-v3 transcripts, inside runs/lv3_ec (made by ec_make_run.py).
#   bash scripts/ec_run_all.sh            (log: runs/lv3_ec/log_ec_<step>.txt; stops at the first failing step)
set -u
cd "$(dirname "$0")/../runs/lv3_ec" || { echo "runs/lv3_ec missing: run scripts/ec_make_run.py first"; exit 1; }
PY="D:/voice rag/aria_p3/.venv/Scripts/python.exe"   # spaCy en_core_web_sm + torch (read-only use)
step() {
  name="$1"; shift
  echo "=== $(date '+%F %T') $name: $*" | tee -a log_ec_all.txt
  t0=$(date +%s)
  PYTHONUNBUFFERED=1 "$PY" "$@" > "log_ec_${name}.txt" 2>&1
  rc=$?
  echo "    exit $rc after $(( $(date +%s) - t0 )) s" | tee -a log_ec_all.txt
  [ $rc -eq 0 ] || { tail -20 "log_ec_${name}.txt"; exit $rc; }
}
step features      scripts/build_features.py timers stop
step router_timers scripts/train_router.py timers
step router_stop   scripts/train_router.py stop
step timers_cv     scripts/timers_cv.py
step router_stats  scripts/router_stats.py
step snr_eval      scripts/e5_snr.py eval
step transfer      scripts/e5_transfer.py
step nested        scripts/e3_nested.py
step accent        scripts/e5_accent.py
echo "=== $(date '+%F %T') ALL DONE" | tee -a log_ec_all.txt
