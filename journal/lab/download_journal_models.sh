#!/usr/bin/env bash
# Journal version (decision 24, 5 Oct): download the models for the lab day to D:\voice rag\models (outside both
# project folders). Resumable: hf download skips files already complete. Log: D:\voice rag\models\download.log
#   Qwen2.5-0.5B-Instruct  Apache-2.0      0.93 GiB  (CPU tests today)
#   faster-whisper-large-v3        MIT     2.88 GiB
#   faster-whisper-large-v3-turbo  MIT     1.51 GiB  (faster fallback)
#   Qwen2.5-3B-Instruct    qwen-research   5.76 GiB  (non-commercial research licence)
#   Qwen2.5-7B-Instruct    Apache-2.0     14.20 GiB
HF="/d/voice rag/aria_p3/.venv/Scripts/hf.exe"
DEST="/d/voice rag/models"
mkdir -p "$DEST"
export HF_HOME="D:/voice rag/hf_home"
export HF_HUB_DISABLE_XET=1   # 5 Oct: the xet backend stalled on Qwen2.5-7B (0.1 MB/s); plain HTTP ran at ~6-7 MB/s
LOG="$DEST/download.log"
for repo in Qwen/Qwen2.5-0.5B-Instruct Systran/faster-whisper-large-v3 mobiuslabsgmbh/faster-whisper-large-v3-turbo \
            Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct; do
  name="${repo##*/}"
  echo "--- $(date '+%F %T') $repo" >> "$LOG"
  "$HF" download "$repo" --local-dir "$DEST/$name" >> "$LOG" 2>&1 || { echo "FAILED $repo" >> "$LOG"; continue; }
  echo "ok $(date '+%F %T') $repo $(du -sh "$DEST/$name" | cut -f1)" >> "$LOG"
done
echo "=== DONE $(date '+%F %T')" >> "$LOG"
