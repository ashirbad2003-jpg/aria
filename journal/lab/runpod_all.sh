#!/usr/bin/env bash
# J1+J2 on a rented RunPod GPU (>= 24 GB; an L40S 48 GB is the safe choice): fine-tune Tier B (Qwen2.5-7B, QLoRA)
# and run it on the evaluation sets. Runs unattended; every step resumes if you start the script again.
#
#   cd /workspace/aria_journal && nohup bash lab/runpod_all.sh > lab/runpod_all.log 2>&1 &
#   tail -f lab/runpod_all.log          # watch it (Ctrl+C stops watching, not the job)
#
# Budget: FT_MINUTES=<n> stops the fine-tune cleanly after n minutes (checkpoint kept). Default 0 = train fully
# (2 epochs, early stopping on dev). The benchmark in step 3 prints the measured minutes per epoch first.
# When it ends, download /workspace/aria_lab_return_*.zip (Jupyter file browser) and TERMINATE the pod.
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS=${MODELS:-/workspace/models}
FT_MINUTES=${FT_MINUTES:-0}
LLM=Qwen2.5-7B-Instruct
TAG=qwen2.5-7b-ft
step() { echo; echo "=== $(date '+%F %T') $*"; }

step "1/6 environment"
[ -x .venv_lab/bin/python ] || bash lab/setup_lab.sh
. .venv_lab/bin/activate
df -h /workspace | tail -1

step "2/6 model $LLM (14.2 GiB, checksummed; resumes)"
python lab/get_models.py --models-dir "$MODELS" --llm 7b --no-whisper

step "3/6 benchmark: 10 fine-tune steps -> results/lab_bench.json"
[ -f results/lab_bench.json ] || python scripts/lab_bench.py --models-dir "$MODELS" --skip-asr
python - <<'EOF'
import json; b = json.load(open("results/lab_bench.json"))
print({k: b.get(k) for k in ("gpu", "vram_gb", "choice", "ft_bench")})
if b.get("vram_gb", 0) < 20:
    raise SystemExit("this GPU has < 20 GB: the plan needs the 7B. Terminate the pod and rent a bigger GPU.")
EOF
read -r BATCH ACCUM < <(python -c "import json; c=json.load(open('results/lab_bench.json'))['choice']; print(c['batch'], c['grad_accum'])")

step "4/6 fine-tune $TAG (batch $BATCH x accum $ACCUM, FT_MINUTES=$FT_MINUTES)"
ARGS=(--model "$MODELS/$LLM" --name "$TAG" --batch "$BATCH" --grad-accum "$ACCUM")
[ "$FT_MINUTES" != "0" ] && ARGS+=(--max-minutes "$FT_MINUTES")
if [ -f "results/ft_$TAG.json" ] && [ -d "models_ft/$TAG/adapter" ]; then
  echo "already trained (results/ft_$TAG.json); delete that file to train again"
else
  python scripts/ft_train.py "${ARGS[@]}" 2>&1 | tee -a lab/ft_train.log
fi

step "5/6 fine-tuned Tier B on dev, the 17 held-out HR commands, calib sample, test sample"
python scripts/ft_infer.py --base "$MODELS/$LLM" --adapter "models_ft/$TAG/adapter" --tag "$TAG" 2>&1 | tee -a lab/ft_infer.log

step "6/6 pack results"
python lab/pack_results.py
ls -la /workspace/aria_lab_return_*.zip
step "DONE: download the zip above, then TERMINATE the pod (a stopped pod still bills for its disk)"
