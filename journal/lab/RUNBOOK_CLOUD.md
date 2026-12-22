# Cloud runbook: Kaggle (Whisper large-v3, free) + RunPod (Tier B fine-tune, paid)

Decided 2 Dec 2026, replacing the DGX lab day (no free slots). Same splits, same settings, same scripts as
`JOURNAL.md`; only the machines change. Everything resumes: re-running a step continues where it stopped.

The kit: `D:\voice rag\aria_lab_kit_cloud.zip` (code + manifests + fine-tune data + Paper 3 small.en transcripts;
no audio, no models: those download on the cloud machine, checksummed).
**SLURP is CC BY-NC:** keep the Kaggle dataset and notebook **Private**, never publish an output.

---------------------------------------------------------------------------------------------------------------------

## A. Kaggle: Whisper large-v3 over all 72,394 SLURP clips (J3 + J4), free

**Once:**
1. kaggle.com -> sign in -> Settings -> **Phone verification** (needed for GPUs and internet).
2. **Datasets -> New Dataset** -> upload `aria_lab_kit_cloud.zip` -> title `aria-kit` -> **Private** -> Create.
3. **Code -> New Notebook** -> File -> **Import Notebook** -> upload `aria_journal/lab/kaggle_asr.ipynb`
   (also next to the zip: `D:\voice rag\kaggle_asr.ipynb`). Title it `aria-asr`.
4. Right-hand panel: **Session options -> Accelerator: GPU T4 x2**, **Internet: On**.
   **Add Input -> Your Work / Datasets -> aria-kit**.

**Each session (~12 h, runs in the background, laptop and phone can be off):**
5. **Save Version -> Save & Run All (Commit) -> Save.**
6. When it finishes (notebook page -> latest version -> **Output**): open
   `aria_journal/results/kaggle_progress.json`. It says how many clips are done per stage.
   The first session also writes `results/kaggle_bench.json` (measured clips/hour): send Claude those numbers and
   Claude works out how many sessions are left.
7. Not finished? **Edit** -> **Add Input -> Your Work -> Notebooks -> aria-asr** (its output). From then on, before
   each new run make sure that input points to the **latest** version. Then step 5 again.
   The notebook merges every earlier transcript it finds, drops duplicates, and carries on in order
   test -> calib -> dev -> train -> rest.
8. Done (log says `ALL SLURP CLIPS TRANSCRIBED`): Output -> **Download** -> put the zip in Downloads and tell
   Claude. Claude merges `cache/asr_large-v3/` into `D:\voice rag\aria_journal`.

GPU time comes from Kaggle's weekly quota (shown under Settings / the notebook's session panel). If a run fails
early, open its log and send Claude the last lines.

---------------------------------------------------------------------------------------------------------------------

## B. RunPod: fine-tune Tier B, Qwen2.5-7B QLoRA (J1 + J2), paid per second

**Once:**
1. runpod.io -> sign up -> **Billing** -> add credit (you do the payment).
2. **Pods -> Deploy**:
   - GPU: **L40S (48 GB)**, the safe choice. An RTX 4090 (24 GB) is cheaper and passes the 20 GB rule, but the
     batch-16 run has never been tried on 24 GB.
   - Template: **RunPod PyTorch** (any recent version).
   - **Edit template**: Container disk 20 GB, **Volume disk 60 GB** (mounted at /workspace).
   - Pricing: **On-Demand** (not Spot: a spot pod can be taken away mid-run).
   - Deploy.
3. When it is running: **Connect -> Jupyter Lab**. Drag `aria_lab_kit_cloud.zip` into the file browser (it lands in
   `/workspace`).
4. Jupyter: **File -> New -> Terminal**, then:
   ```
   cd /workspace && (unzip -oq aria_lab_kit_cloud.zip || python3 -c "import zipfile; zipfile.ZipFile('aria_lab_kit_cloud.zip').extractall('.')") && cd aria_journal
   nohup bash lab/runpod_all.sh > lab/runpod_all.log 2>&1 &
   tail -f lab/runpod_all.log
   ```
   It sets up Python, downloads the 7B (checksummed), benchmarks 10 training steps, fine-tunes, runs the fine-tuned
   Tier B on dev / 17 held-out HR commands / calib sample / test sample, and packs the results.
   You can close the browser: the job keeps running (nohup). Reconnect and `tail -f lab/runpod_all.log` to look.
5. **After step 3/6 in the log** (about 20-40 min in): send Claude the line with `minutes_per_epoch`. That is the
   measured training time, so the cost is known before most of it is spent. To cap it, stop the job
   (`pkill -f runpod_all.sh; pkill -f ft_train.py`) and restart with a budget:
   `FT_MINUTES=120 nohup bash lab/runpod_all.sh > lab/runpod_all.log 2>&1 &` (it resumes from its checkpoint).
6. Log ends with `DONE`: in Jupyter, right-click `/workspace/aria_lab_return_<date>.zip` -> **Download**.
   Then on runpod.io **Terminate** the pod. A running pod bills even when idle, and a stopped pod still bills for its
   disk.

**Later (once Kaggle has finished):** the fine-tuned Tier B on the large-v3 transcripts needs one more short pod
session: upload the merged kit and run
`python scripts/ft_infer.py --base /workspace/models/Qwen2.5-7B-Instruct --adapter models_ft/qwen2.5-7b-ft/adapter --tag qwen2.5-7b-ft --asr large-v3 --sets calib test`.

---------------------------------------------------------------------------------------------------------------------

## What stays on the laptop (CPU, as in Paper 3)
Merge the returned zips (`scripts/import_lab_results.py`), then Tier A + features + routers R0-R3 on the large-v3
transcripts, E1/E2/E4/E5, J5 (Tier A out-of-domain check). Test is scored once per configuration.
