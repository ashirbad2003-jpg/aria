# ARIA journal configuration: run log

Brief and rules: `JOURNAL.md`. The conference configuration (`D:\voice rag\aria_p3`) is frozen; this folder started as
a copy of its code, data manifests, domains and caches (asr, features, seq, tierb) on 2026-10-05.

## 2026-10-05, decision 24 and preparation for the lab day (6 Oct)
- **Decisions (Ashirbad, 5 Oct).** Journal upgrades J1-J6 approved ("all if possible"). The lab is available
  6 Oct from 3 pm (~3-5 h); the GPU type is not known exactly. Models are downloaded today. J2 (REFUSE examples)
  approved.
- **Workspace.** `D:\voice rag\aria_journal`: aria/, scripts/, domains/, data/manifests, cache/{asr, features, seq,
  tierb} copied from aria_p3 (264 MB); separate `.venv` (Python 3.11.9) with the same base pins as aria_p3 plus
  transformers/peft/accelerate/datasets.
- **Models** (`D:\voice rag\models`; licence and size checked on the Hugging Face API before downloading):
  - Qwen2.5-7B-Instruct: Apache-2.0, 14.20 GiB
  - Qwen2.5-3B-Instruct: "other" = qwen-research (non-commercial research), 5.76 GiB
  - Qwen2.5-0.5B-Instruct: Apache-2.0, 0.93 GiB; CPU tests only
  - faster-whisper-large-v3: MIT, 2.88 GiB
  - faster-whisper-large-v3-turbo: MIT, 1.51 GiB
- **J1/J2 data** (`scripts/ft_data.py` -> `data/ft/`):
  - train: 21,403 examples = 9,209 gold texts + 12,074 small.en transcripts of training clips + 120 refusals
    (40 HR commands x 3); all 60 intents present
  - dev: 4,074 (2,033 gold + 2,041 transcripts)
  - held out: 17 HR commands
  - Not taught as refusals: C58-C60, C63, C64, which are ordinary SLURP requests (flight, weather, email, music,
    cricket), and the ambiguous scheduling commands C48, C49. Reasons are recorded in `data/ft/ft_meta.json`.
  - The plan format is Paper 3's (first value per slot type).
- **Pairing check.** The small.en transcripts that `ft_infer.py` feeds the fine-tuned model for the 600 test and 600
  calibration clips are identical to Paper 3's Tier B inputs (1,200/1,200), so the J1 comparison is paired.
- **Scripts:**
  - `ft_train.py`: plain transformers Trainer, answer-only loss, 4-bit NF4 + LoRA r 16, early stopping on a
    400-example dev subset, `--max-minutes` time box, resumable.
  - `ft_infer.py`: Paper 3 validator and cache format.
  - `run_asr_gpu.py`: new cache `cache/asr_<tag>/`; Paper 3's clips first.
  - `lab_bench.py`
  - `lab/setup_lab.ps1`, `copy_to_usb.ps1`, `copy_back.ps1`, `RUNBOOK.md`
- **Laptop smoke tests (CPU, Qwen2.5-0.5B, 5 Oct ~19:10-19:20). All passed after these fixes:**
  - transformers 5.18 removed `warmup_ratio` (it is now a fractional `warmup_steps`) and renamed `torch_dtype` to
    `dtype`. `ft_train.py` and `ft_infer.py` now pick whichever names the installed version has, so they work on
    4.x and 5.x.
  - `ft_train.py`: 5 steps; loss falls 1.17 -> 1.02; dev eval; checkpoint and adapter written. A re-run reports
    "resuming from the last checkpoint", and the dev loss is identical across runs (deterministic, seed 42).
  - `ft_infer.py` on 4 items per set:
    - correct inputs
    - JSON answers checked by Paper 3's validator (unknown intents -> INVALID)
    - Paper 3 cache format
    - resume skips items already done
  - `run_asr_gpu.py` (small.en on CPU, plumbing only):
    - benchmark mode
    - the full pass with `--max-clips` and resume
    - stage sizes: test 13,078 / calib 4,072 / dev 2,041 / train 12,074, then 28,419 + 6,061 + 6,649
    - The transcripts are identical to the Paper 3 small.en cache, which confirms the settings are the same.
  - `lab_bench.py` without a GPU stops with a clear message.
  - The 3 PowerShell scripts parse without errors.
  - All test outputs were deleted.
- **Lab requirements:** `lab/requirements_lab.txt` pins the versions tested here (transformers 5.18.0, peft 0.21.2,
  accelerate 1.15.0, faster-whisper 1.2.1, ctranslate2 4.8.2, ...). bitsandbytes stays unpinned because it is
  GPU-only and cannot be tested here. `setup_lab.ps1` accepts Python 3.10-3.12 and picks the torch CUDA build
  from the driver's CUDA version.
- **Not testable without the lab GPU:** 4-bit loading (bitsandbytes), CTranslate2 on CUDA, real speeds. These are
  the first things `lab_bench.py` checks tomorrow.
- **Model downloads (5 Oct, 18:57-20:21).** 0.5B, large-v3, large-v3-turbo and 3B downloaded normally (about 6-8 MB/s).
  - The first Qwen2.5-7B attempt stalled for two reasons. The background job was stopped at the tool's 30-min limit,
    and its orphaned `hf.exe` then hung. A detached restart with the default "xet" backend reached only 0.1 MB/s.
  - It was restarted with `HF_HUB_DISABLE_XET=1` (plain HTTP, resumable) as a separate Windows process: about
    6-7 MB/s, all 4 weight files done by 20:21.
  - Stale `.incomplete` files from the failed attempts were deleted.
  - `lab/download_journal_models.sh` now sets `HF_HUB_DISABLE_XET=1`.
  - A stray copy of the download script, put into `aria_p3/scripts` by mistake earlier today, was removed, so aria_p3
    is unchanged. The script lives in `lab/`.
- **Integrity.** `lab/verify_models.py` hashes every model file against the SHA-256 published by the Hugging Face
  API and stores the expected values in `models/checksums.json`. At the lab, the same script with `--offline`
  re-checks the copy from the USB drive.
- **Copy script.** `lab/copy_to_usb.ps1` also takes `-Dest <folder>` (external disk) and refuses FAT32 drives.
- **20:2x: all 9 model files verified against Hugging Face's SHA-256 (ALL MODEL FILES VERIFIED):**
  - 7B: 4 shards
  - 3B: 2 shards
  - 0.5B
  - large-v3
  - large-v3-turbo
  - The expected values are stored in `D:\voice rag\models\checksums.json` for the offline re-check at the lab.
  - **The lab kit is ready.** The only step left is copying it to a USB drive or external disk.

## 2026-10-06 00:20-00:45: no-pendrive route (Ashirbad has no USB drive)
- **New lab plan.** Only a small kit travels: `D:\voice rag\aria_lab_kit_small.zip`, 6.5 MB, 131 files (code, SLURP
  manifest, ft data, small.en SLURP transcripts, domains/slurp, lab scripts, checksums). Ashirbad sends it to himself
  through any cloud or messenger.
- **At the lab:**
  - `lab/get_models.py` downloads the models from Hugging Face: 7B if the GPU has >= 20 GB, else 3B, plus
    large-v3; plain HTTP; each file checked against `lab/checksums.json` (verified 5 Oct).
  - `lab/get_slurp_audio.py` downloads slurp_real.tar.gz from Zenodo record 4274930: 3,918,185,662 B, md5
    9efc0f058ced47bf5131c7cb2cade513, the same file as Paper 3. Single connection, resumable; Zenodo answered a
    ranged request with 206. The script checks the md5, extracts, and checks the manifest paths.
  - `lab/pack_results.py` zips the outputs (adapter + newest checkpoint + new caches + logs) to send home.
- **Tests:**
  - The kit was unzipped into an empty folder, and ft_train (0.5B, CPU), ft_infer, the run_asr_gpu benchmark,
    verify_models --offline and pack_results all ran from that copy.
  - get_models against the existing models folder: files already complete were skipped, checksums OK.
  - get_slurp_audio's check step against the local SLURP copy: 72,395 flac files; 2,000/2,000 manifest paths found.
  - The test folder was deleted afterwards.
- `lab/RUNBOOK.md` was rewritten with the no-pendrive route as the main path; the USB route is kept as a footnote.
- `verify_models.py` now has `--only`, skips absent models offline, and falls back to `lab/checksums.json`.

## 2026-12-02 00:15-00:50: no DGX slots -> Kaggle (ASR) + RunPod (fine-tune)
- **Decision (Ashirbad, 2 Dec):** the Sharda DGX H100 has no free slots for this work. The GPU jobs move to the
  cloud: Kaggle's free 2 x T4 for Whisper large-v3 (J3/J4), a rented RunPod GPU (L40S 48 GB suggested) for the
  Tier B fine-tune (J1/J2). Splits, settings and scripts unchanged; the lab day of 6 Oct never ran, so no GPU
  speed has been measured yet. The first session on each service runs the benchmark first.
- **Code changes (all resumable as before):**
  - `aria/asr_whisper.py`: `device_index` argument (default 0, so earlier behaviour is unchanged).
  - `scripts/run_asr_gpu.py`:
    - `--gpus N` spreads the workers over N GPUs (worker k -> GPU k % N; CUDA only).
    - `--max-minutes` stops cleanly at a deadline, for Kaggle's 12 h sessions.
    - Prints new clips per stage.
  - `lab/get_models.py`: `--llm none` and `--no-whisper`.
  - **New:**
    - `lab/kaggle_asr.py` + `lab/kaggle_asr.ipynb`: one Kaggle session. Kit -> /kaggle/working; transcripts
      from earlier sessions are merged with duplicates and cut-off lines dropped. Models and audio go to /tmp,
      never into the saved output (CC BY-NC). The first session benchmarks 2 vs 4 workers. Then it
      transcribes until the budget is used and writes results/kaggle_progress.json.
    - `lab/runpod_all.sh`: setup -> 7B download -> 10-step benchmark -> fine-tune (optional FT_MINUTES cap)
      -> ft_infer -> pack.
    - `lab/RUNBOOK_CLOUD.md`: the steps on both services.
- **Tests on the laptop (CPU):**
  - run_asr_gpu with large-v3-turbo int8, 2 workers, `--gpus 2`, `--max-clips 4`: 4 clips. A second run
    skipped those 4 and stopped at `--max-minutes 0.05` after 1 clip.
  - The test cache was deleted afterwards.
  - kaggle_asr's kit, merge and progress steps on fake Kaggle folders: the kit was found and extracted.
    Duplicate transcripts, a cut-off last line and an error for a clip that was later transcribed were all
    dropped. A repeated merge was unchanged.
  - Totals per stage (from the manifest): 72,394 SLURP clips, in this order:
    | Stage | Clips |
    |---|---|
    | test_paper3 | 13,078 |
    | calib_paper3 | 4,072 |
    | dev_paper3 | 2,041 |
    | train_paper3 | 12,074 |
    | train_rest | 28,419 |
    | calib_rest | 6,061 |
    | dev_rest | 6,649 |
  - Not testable here: anything needing a CUDA GPU (Kaggle libraries, the RunPod run).

## 2026-12-01 evening (IST): first cloud runs
- **RunPod (A40 48 GB, On-Demand, $0.61/h incl. disks; Ashirbad added $11 credit):**
  - `lab/runpod_all.sh` first failed with `set: pipefail\r`: the file had Windows line endings. It was fixed on
    the pod with `sed -i 's/\r$//'` and in the kit.
  - Setup on the pod: torch 2.15.0+cu132, CUDA visible, A40.
  - Qwen2.5-7B: 4 shards downloaded in 2.1 min, all checksums OK.
  - Benchmark (results/lab_bench.json on the pod): 7.87 s/step over 10 steps, 669 steps/epoch, 87.7 min/epoch,
    batch 16 x accum 2.
  - Full fine-tune started 20:30 (pod clock): 21,403 train examples, 1,338 steps planned. The progress bar
    showed 5.42 s/it after 49 steps; the logged loss went 1.59 -> 0.21 over the first 40 steps.
- **Kaggle session 1 (2 x T4) failed after 1,126 s:**
  - Whisper large-v3 downloaded and verified.
  - SLURP audio: 3.65 GiB from Zenodo at about 4-6 MB/s, md5 OK, 72,395 flac files.
  - Every benchmark clip failed (2 and 4 workers, and again after installing the CUDA 12 cuBLAS/cuDNN wheels).
    The benchmark report then crashed on a division by zero, so the clip error itself was never printed.
  - Quota used: about 19 min of the 30 h/week.
- **Fixes:**
  - run_asr_gpu.py prints the clip errors when every clip fails.
  - kaggle_asr.py runs a precheck first: Whisper on a generated 3 s clip on each GPU, before the audio
    download. It tries, in order: libraries as installed, then CUDA 12 cuBLAS/cuDNN 9 wheels, then CUDA 13
    wheels, printing the traceback for each. It stops early if none works.
  - lib_env now covers both the nvidia/<lib>/lib and the nvidia/cu13/lib layouts.
  - Precheck tested on the laptop: GPU mode failed cleanly with "CUDA driver version is insufficient" (no
    NVIDIA GPU here); CPU mode ran OK.
- **Kaggle session 2 (216 s, stopped by the precheck):** Whisper failed on both GPUs with
  `TypeError: open() got an unexpected keyword argument 'metadata_errors'`. The cause is in decoding, not CUDA:
  Kaggle's preinstalled PyAV is incompatible with faster-whisper 1.2.1. Kaggle runs Python 3.13.
  - Fix: pin av==18.1.1 in kaggle_asr.py. The laptop has 18.1.0; PyPI yanked 18.1.0 for a double free on custom
    channel layouts, and 18.1.1 is the fixed release.
  - The two CUDA library fallbacks were not needed for this error.
- **RunPod run finished 22:10 (pod clock); zip downloaded to `D:\voice rag\aria_lab_return_20261201_2210.zip`.**
  - Size 598,301,914 B, identical to the pod's `ls`. Zip test OK, 26 files.
  - Fine-tune (results/ft_qwen2.5-7b-ft.json):
    - Stopped by early stopping (patience 3) at step 900 = 1.345 epochs, after 84.9 min on the A40.
    - Best dev loss 0.0804 (train loss 0.1020). The saved adapter is the best checkpoint.
    - No time cap was used.
  - ft_infer (lab/ft_infer.log):
    - dev exact plan 2444/4074 = 0.5999. Dev mixes gold text and small.en transcripts, so this is NOT
      comparable with Paper 3's test numbers.
    - Held-out HR commands: REFUSE 16/17.
    - calib and test samples (600 each) answered; scoring is on the laptop.
  - Next: merge into aria_journal without overwriting the laptop's RUN_LOG.md / NEXT_STEPS.md, then score the
    test sample paired with Paper 3's prompt-only Tier B.
- Merged into aria_journal (24 files, no conflicts; pod logs in lab/runpod/, pod copies of RUN_LOG/NEXT_STEPS skipped).

## 2026-12-02 08:34 (Kaggle clock): Kaggle session 3 (version 3) finished, 41,907 s
- Precheck passed with the libraries as installed, after pinning av==18.1.1.
- SLURP audio: 3.65 GiB at about 2-4 MB/s, md5 OK.
- **Benchmark, 60 test clips, large-v3 float16, 2 x T4, no errors:**
  | Workers | Seconds | Clips/hour |
  |---|---|---|
  | 2 | 18.3 | 11,776 |
  | 4 | 18.4 | 11,750 |
  2 workers were chosen.
- **Clips transcribed, 65,746 of 72,394:**
  | Stage | Done | Time |
  |---|---|---|
  | test_paper3 | 13,078 / 13,078 | 68.4 min |
  | calib_paper3 | 4,072 / 4,072 | 21.3 min |
  | dev_paper3 | 2,041 / 2,041 | 10.7 min |
  | train_paper3 | 12,074 / 12,074 | 62.6 min |
  | train_rest | 28,419 / 28,419 | 148.9 min |
  | calib_rest | 6,061 / 6,061 | 31.8 min |
  | dev_rest | 1 / 6,649 | stopped at the --max-minutes 660 deadline |
  The progress lines show 11,100-11,500 clips/h.
- **Bug found from the log timestamps:** there were long idle gaps between stages. The gap before train_rest was
  23,000.5 - 14,192.4 = 8,808 s. Cause: run_asr_gpu.py re-read the whole growing cache file once per clip
  (`i not in cached(out)` inside the list comprehension).
  - Fix: read it once per stage.
  - Sum of the gaps between stage end and next stage start, from the log: 540 + 349 + 2,312 + 8,808 + 3,669
    + 4,382 = 20,060 s.

## 2026-12-02 12:30-13:12 (Kaggle clock): Kaggle session 4 (version 4), 2,502.9 s; ALL 72,394 SLURP CLIPS TRANSCRIBED
- Inputs: dataset v4 (kit with the per-stage cache fix) + the version-3 output.
  - Merge: slurp.jsonl 65,746 lines, slurp_errors.jsonl 0 lines.
- Precheck passed (as installed).
- Benchmark, 60 clips: 2 workers 11,734 clips/h, 4 workers 11,809 clips/h -> 4 workers used.
- Stages already complete were skipped in about 1-2 s each; the per-stage fix works.
- dev_rest: 6,648 new clips in 34.3 min.
- Final progress: 72,394 / 72,394 done in every stage. Error file empty.
- Kaggle GPU time used on the four versions this week (log run times): 1,125.6 + 216.0 + 41,907.3 + 2,502.9 s.
- Next: download the version-4 Output, check it, merge cache/asr_large-v3/ into aria_journal.
- **Version-4 output downloaded and merged.**
  - Ashirbad saved `cache/asr_large-v3/slurp.jsonl` from the Kaggle output viewer through Chrome as
    `D:\voice rag\slurp.txt`, 39,242,461 B; Kaggle showed 39.24 MB.
  - Check before merging:
    - 72,394 records, 72,394 unique ids, 0 duplicates, 0 unparseable or incomplete lines.
    - All model = large-v3; no CRLF, no BOM.
    - Covers all 72,394 manifest ids: 0 missing, 0 extra.
  - Copied unchanged (cmp identical) to `cache/asr_large-v3/slurp.jsonl`, with an empty slurp_errors.jsonl
    (the Kaggle error file was 0 B).
  - **J3 + J4 ASR is complete.**

## 2026-12-02 evening: first journal numbers (laptop, CPU; test evaluated only)
- **J1 Tier B: `scripts/j1_compare.py` -> results/J1/tierb_compare.csv, tierb_per_clip.csv.**
  - Paper 3's Tier B samples, 600 test + 600 calib, all on the same small.en text.
  - The prompt-only rows reproduce aria_p3 results/tierb/test_scores.csv exactly; the script refuses to run
    otherwise.
  - Test correct-plan rates:
    | Tier B | Correct plan | 95% CI | Intent correct | Refuse | Invalid |
    |---|---|---|---|---|---|
    | 3B prompt | 0.145 | 0.1175-0.1798 | | | |
    | 7B prompt | 0.1917 | 0.1593-0.226 | 0.6133 | 0.0633 | 0 |
    | 7B fine-tuned | 0.4767 | 0.4351-0.5165 | 0.77 | 0.0033 | 0.01 |
  - Fine-tuned minus 7B prompt, paired: +0.285 [0.2397, 0.3288], bootstrap p < 0.001 (no resample <= 0 out of
    1,000). Only the fine-tuned model right on 190 clips, only the prompt model on 19.
  - Calib: 7B fine-tuned 0.48 vs 7B prompt 0.235; diff +0.245 [0.2013, 0.2928].
- **J3 WER: `scripts/wer_compare.py` -> results/asr/wer_compare.csv.**
  - Same normalisation and corpus WER as wer.py; bootstrap by slurp_id, 1,000, seed 42.
  - The small.en rows reproduce aria_p3 results/asr/wer.csv exactly.
  - Paired 31,265 clips: large-v3 0.1394 [0.136, 0.1429] vs small.en 0.2087; diff -0.0692 [-0.0718, -0.0666].
  - Test 13,078 clips: 0.139 vs 0.2088 (diff -0.0698).
    - far_field: 0.1704 vs 0.2688 (diff -0.0984).
    - headset: 0.1048 vs 0.1435 (diff -0.0387).
  - large-v3 on all 72,394 clips: 0.1399. All paired p < 0.001.

## 2026-12-02 21:03-21:40: J3/J4 routers on large-v3 (laptop CPU)
- **Method:** `scripts/make_asr_runs.py` creates run folders under runs/.
  - Each run uses the UNCHANGED Paper 3 code (build_features, train_router, save_r3_seeds, router_stats), Paper 3's
    Tier A D1 (built from gold train text, cmp-identical to aria_p3) and the transcripts of that run.
  - Interpreter: aria_p3/.venv, the exact Paper 3 package versions, used read-only. The journal venv lacks spaCy's
    en_core_web_sm.
  - Runs: p3check (small.en, 31,265 clips), lv3_sub (large-v3, the same 31,265 clips), lv3_full (large-v3, all
    72,394 clips).
  - Times: p3check 487 s, lv3_sub 505 s, lv3_full 698 s, from runs/run_all.log.
  - Two false starts (missing spaCy model, missing results/ subfolders) were fixed and everything was re-run from
    scratch.
- **Protocol check:** p3check reproduces Paper 3's results/E1/stats.csv (18 SLURP/brief/utterance rows) and
  E2/gap.csv exactly.
- **Results: `scripts/asr_runs_compare.py` -> results/J3/routers_compare.csv, routers_compare.md.**
  - Tier A, all test clips:
    | Recogniser | y_intent | y_exec |
    |---|---|---|
    | small.en | 0.5989 | 0.3652 |
    | large-v3 | 0.6404 | 0.4033 |
  - Router population: 12,885 test clips (small.en) vs 12,873 (large-v3).
  - R3 AUC:
    | Run | R3 AUC | 95% CI |
    |---|---|---|
    | small.en | 0.8185 | 0.8023-0.8351 |
    | lv3_sub | 0.8173 | 0.7994-0.834 |
    | lv3_full | 0.8225 | 0.8044-0.8388 |
  - R3 silent failures at 20% escalation: 0.445 -> 0.4125 (lv3_sub) -> 0.4097 (lv3_full).
  - Paired d_AUC within each run:
    | Pair | small.en | lv3_sub | lv3_full |
    |---|---|---|---|
    | R0->R1 | +0.0112 | +0.0043 (p 0.008) | +0.0050 (p 0.01) |
    | R1->R2 | +0.0092 | +0.0103 | +0.0104 |
    | R2->R3 | +0.0537 | +0.0623 | +0.0658 |
    All other pair p-values are < 0.001.
- Not done yet: paired tests ACROSS runs (lv3_sub vs lv3_full share the same 12,873-clip router population); E4 replay
  with the fine-tuned Tier B; the crossfit variant.

## 2026-12-09 ~22:05-22:12: J3/J4 paired test, routers on all large-v3 clips (lv3_full) vs Paper 3's clips (lv3_sub)
- Command: `aria_p3/.venv python scripts/j3_paired.py` (new script; it reuses runs/lv3_sub/scripts/router_stats.py
  unchanged). Runtime 409 s.
- Checks passed:
  - Both runs have the same 12,873 SLURP test clips (2,939 utterances), the same y_exec (rate 0.4097) and the same
    clusters.
  - Resampling: 1,000 resamples, seed 42, all used; R3 variants averaged over their seeds inside each resample.
  - d = full - sub.
- Utterance-level bootstrap, AUC (raw score):

  | Model | lv3_sub | lv3_full | d [95% CI] | p |
  |---|---|---|---|---|
  | R0 | 0.7403 | 0.7415 | +0.0012 [-0.0002, 0.0024] | 0.084 |
  | R1 | 0.7447 | 0.7464 | +0.0018 [0.0002, 0.0032] | 0.028 |
  | R2 | 0.7551 | 0.7569 | +0.0019 [0.0004, 0.0034] | 0.018 |
  | R3 | 0.8173 | 0.8225 | +0.0052 [0.0021, 0.0087] | < 0.001 (0 of 1,000 resamples) |
  | R3 (lambda 2) | 0.8153 | 0.8226 | +0.0072 | < 0.001 |
  | R3 (lambda 4) | 0.8139 | 0.8223 | +0.0084 | < 0.001 |
  | R3nolp | 0.8174 | 0.8238 | +0.0064 | < 0.001 |
  | R1, intent label | 0.7186 | 0.7259 | +0.0073 | < 0.001 |
  | R2, intent label | 0.7274 | 0.7339 | +0.0065 | < 0.001 |

- Silent failures at 20% escalation:
  - R3: 0.4125 -> 0.4097, d -0.0028 [-0.0042, -0.0013], p < 0.001.
  - R0-R2: changes of -0.0009 to -0.0016, not significant (p 0.19-0.45).
- Silent-failure rate at the risk tau (c_sf = 5) went UP with more training data for most exec-label models:
  - R0: 0.0017 -> 0.0069, p < 0.001.
  - R3: 0.0053 -> 0.0099, p < 0.001.
  - R2: 0.0031 -> 0.0061, p 0.054.
  - Not analysed yet: whether this comes from different calibrated tau values. The escalation rate at the risk tau
    is not in router_preds stats; check it before writing about it.
- Clip-level bootstrap: same point values, narrower CIs (all AUC p < 0.001, R0 included).
- Output: results/J3/paired_full_vs_sub.csv, results/J3/paired_full_vs_sub.log.
- Reading: training on all 72k clips (instead of Paper 3's subset) gives small but significant AUC gains, largest for
  the sequence encoder R3 (+0.005 to +0.008). It does not lower the silent-failure rate at the risk tau.

## 2026-12-09 22:12: Kaggle kit for the fine-tuned Tier B on large-v3 transcripts (E4 input), built and checked
- scripts/ft_infer.py: new options (backup scripts/ft_infer.py.bak_20261209):
  - `--device-map auto`: 2 x T4.
  - `--out-root`.
  - The hw and dtype are recorded per answer.
  - dtype is bf16 only on compute capability >= 8 (A40 unchanged); fp16 on T4.
- New files:
  - lab/kaggle_tierb.py and lab/kaggle_tierb.ipynb;
  - scripts/build_tierb_kit.py, which writes D:/voice rag/aria_tierb_kit.zip (68 files, 154,791,260 bytes; the
    small.en and large-v3 transcripts of the 1,200 sample clips only).
- Unpacked kit checked on the laptop:
  - 600 test + 600 calib inputs per recogniser;
  - the plan schema builds;
  - output names `slurp[_calib]_qwen2.5-7b-ft[@large-v3].jsonl` under cache_kaggle/.
- Plan on Kaggle: the base model is downloaded and SHA-256-checked against D:/voice rag/models/checksums.json, then
  four runs: large-v3 test, large-v3 calib, small.en test, small.en calib. The two small.en runs are a CONTROL
  against the A40 bf16 answers of 1 Dec.
- Follow-up (same evening): the rise in silent failures at the risk tau is a change of operating point, not a worse
  router. Escalation rate at the risk tau (c_sf = 5), test, from router_preds (escalate = s < tau):

  | Model | lv3_sub escalation | lv3_full escalation | lv3_sub silent | lv3_full silent |
  |---|---|---|---|---|
  | R0 | 0.9796 | 0.9343 | 0.0017 | 0.0069 |
  | R1 | 0.9621 | 0.9441 | 0.0061 | 0.0054 |
  | R2 | 0.9703 | 0.9341 | 0.0031 | 0.0061 |
  | R3 | 0.9536 | 0.9090 | 0.0053 | 0.0099 |

  - The calibration-chosen taus changed (e.g. R0 read 0.78 -> 0.85, write 0.78 -> 0.73).
  - With c_sf = 5 both runs escalate over 90% of test clips, so Tier A keeps under 10%.
  - The fixed-escalation comparison (silent failures at 20% escalation) is the fair one, and there R3 improves
    (p < 0.001).

## 2026-12-10 Kaggle job 2 (aria-tierb-lv3), Version 1 failed, Version 2 committed

- Version 1 (GPU T4 x2) sat in Kaggle's queue for about 2 h, then ran for 218.2 s and stopped at the 8-item smoke test, so no answers were produced (output 0 B).
- What did work in V1: the pip pins installed (torch 2.11.0+cu130 from the image, transformers 5.18.0, peft 0.21.2, accelerate 1.15.0, huggingface_hub 1.33.0, numpy 2.1.3, Python 3.13.16, 2 x Tesla T4), and the base model check passed ("base model OK: 4 shards match the laptop SHA-256").
- The failure: `PeftModel.from_pretrained` raised `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported`. Kaggle's image ships torchao 0.10.0, and peft 0.21.2 checks torchao whenever it is installed. This job does not use torchao.
- Fix: the Kaggle notebook cell now runs `python -m pip uninstall -y -q torchao` before the driver, and `lab/kaggle_tierb.py` on the laptop got the same uninstall step after the pip pins, for future kit builds. Same pinned versions otherwise; no change to the model, the prompts or the decoding settings.
- Version 2 committed (Save & Run All, GPU T4 x2).

## 2026-12-10 Kaggle job 2 finished (Version 2) + J4 scoring

- Kaggle aria-tierb-lv3 Version 2 (scriptVersionId 380482156), GPU T4 x2: "Successfully ran in 1241.7s", driver total_s 1220.8.
  Base model SHA-256 OK (4 shards); smoke test 8/8 PLAN. All four runs exit 0, 600 rows each, hw "Tesla T4 x2", dtype float16.
  | run | PLAN | INVALID | REFUSE | secs | mean batched latency s/item |
  |---|---|---|---|---|---|
  | large-v3 test | 590 | 10 | 0 | 240.6 | 0.3623 |
  | large-v3 calib | 589 | 10 | 1 | 255.3 | 0.3871 |
  | small.en test | 592 | 6 | 2 | 245.7 | 0.3709 |
  | small.en calib | 588 | 11 | 1 | 251.6 | 0.3814 |
- Output downloaded by Ashirbad as results.zip (109,394 B) to Downloads; unpacked to aria_journal/cache_kaggle/tierb/ (4 jsonl, 600 unique ids each) + cache_kaggle/tierb_kaggle_summary.json.
- Command: `"D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j4_tierb_lv3.py` (1.5 s). Bootstrap 1,000 resamples of utterance clusters, seed 42. Outputs results/J4/tierb_lv3.csv, results/J4/tierb_lv3_per_clip.csv.
  Correct-plan rate (y_exec of the Tier B plan), 95% CI:
  | split | A40 small.en | T4 small.en | T4 large-v3 |
  |---|---|---|---|
  | test | 0.4767 [0.4351, 0.5165] | 0.4850 [0.4450, 0.5245] | 0.5467 [0.5041, 0.5871] |
  | calib | 0.4800 [0.4258, 0.5301] | 0.4817 [0.4278, 0.5310] | 0.5367 [0.4841, 0.5872] |
  Paired differences:
  | split | pair | diff | 95% CI | p | identical answers | only 2nd right / only 1st right |
  |---|---|---|---|---|---|---|
  | test | T4 small.en - A40 small.en | +0.0083 | [0.0017, 0.0166] | 0.01 | 0.9617 | 5 / 0 |
  | test | T4 large-v3 - T4 small.en | +0.0617 | [0.0329, 0.0893] | 0.0 (none of 1,000) | 0.71 | 58 / 21 |
  | test | T4 large-v3 - A40 small.en | +0.0700 | [0.0401, 0.0987] | 0.0 (none of 1,000) | 0.695 | 63 / 21 |
  | calib | T4 small.en - A40 small.en | +0.0017 | [-0.0035, 0.0081] | 0.866 | 0.97 | 2 / 1 |
  | calib | T4 large-v3 - T4 small.en | +0.0550 | [0.0311, 0.0806] | 0.0 (none of 1,000) | 0.7067 | 46 / 13 |
  | calib | T4 large-v3 - A40 small.en | +0.0567 | [0.0327, 0.0808] | 0.0 (none of 1,000) | 0.7083 | 47 / 13 |
- Hardware control: T4 fp16 vs A40 bf16 on the same small.en transcripts gives the same answer on 96.2% (test) / 97.0% (calib) of clips.
  On test the T4 run is 0.83 points higher (5 clips right only on T4, 0 only on A40; p = 0.01); on calib no difference (p = 0.866).
  So the hardware/precision change moves a few answers. The fair large-v3 effect is the same-hardware pair (T4 large-v3 vs T4 small.en): +6.17 points test, +5.50 calib.
- Not done yet: E4 replay with the T4 large-v3 Tier B answers.

## 2026-12-10 J4-E4: full journal system vs Paper 3 system (E4 replay)

- New script scripts/j4_e4_system.py (14 s). `"D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j4_e4_system.py`
  -> results/J4E4/{summary.csv, comparisons.csv, cost_curve.csv, system_tau.json, repro_check.csv}.
- Same 600 test clips for every system (tierb_sample_slurp.json); taus chosen on the 600 calib clips only. Bootstrap
  1,000 utterance resamples, seed 42, shared across systems (paired). Latency not reported (no CPU timings yet for
  large-v3 or the fine-tuned 7B).
- Systems: P3 = small.en + Paper 3 routers + prompt-only 7B; P3+ft = same + fine-tuned 7B (T4); P3+ft_A40 = same with
  the 1 Dec A40 answers; J = large-v3 + lv3_full routers + fine-tuned 7B on large-v3 (T4).
- Under large-v3, Tier A gives no parse on 3/600 test and 5/600 calib sample clips: routed to Tier B always (brief's
  route rule); under "Tier A only" they count as not executed. Caveat: the sample was stratified on Paper 3's R2 deciles,
  so these are means over the fixed 600 clips, not a reweighted estimate of the large-v3 test population.
- Reproduction: the P3 rows match Paper 3's published results/E4/system_tau_test.csv on 96/96 values.
- System y_exec at the calibration "system" tau, risk classes, c_sf = 5 (95% CI):
  | system | R2 | R2 escalated | R3 | R3 escalated | Tier A only | Tier B only | oracle |
  |---|---|---|---|---|---|---|---|
  | P3 | 0.3033 [0.2644, 0.3418] | 0.5817 | 0.3063 [0.2677, 0.3447] | 0.5800 | 0.3533 | 0.1917 | 0.4333 |
  | P3+ft | 0.4833 [0.4435, 0.5236] | 0.9600 | 0.4813 [0.4414, 0.5215] | 0.9057 | 0.3533 | 0.4850 | 0.5350 |
  | J | 0.5450 [0.5024, 0.5848] | 0.9767 | 0.5437 [0.5006, 0.5838] | 0.9167 | 0.3883 | 0.5467 | 0.5967 |
- Paired (same clips): J - P3 at system tau risk c_sf 5: R2 +0.2417 [0.1967, 0.2834], R3 +0.2373 [0.1938, 0.2766], both
  p 0.000 (none of 1,000 resamples). J - P3+ft (the ASR + router upgrade with the same Tier B model): R2 +0.0617
  [0.0324, 0.0899], R3 +0.0623 [0.0333, 0.0901]. P3+ft - P3 (Tier B upgrade only): R2 +0.1800, R3 +0.1750.
  Hardware: P3+ft - P3+ft_A40 +0.0083 [0.0017, 0.0166], p 0.01 (same as the J4 Tier B check).
- Surprising, stated plainly: with the fine-tuned Tier B (better than Tier A on these clips: 0.4850 vs 0.3533, and
  0.5467 vs 0.3883 on large-v3), the calibration cost rule escalates 91-100% of commands, and the routed system is not
  better than Tier B alone (J R2 -0.0017 [-0.0100, 0.0050], p 0.912; J R3 -0.0030 [-0.0126, 0.0054], p 0.588). The
  oracle (either tier right) is 0.5967 for J, so 0.05 of y_exec is left that the router does not find: the router
  predicts Tier A's success, not which tier is right. The router still buys fewer LLM calls at a small y_exec cost
  (J, R3, one global tau, cost_curve.csv): escalated 0.5003 -> y_exec 0.5053; 0.6927 -> 0.5347; 0.9990 -> 0.5467.
  The cost rule has no latency term, so it does not price those LLM calls.

## 2026-12-10 J4-E4 oracle gap (correction of the entry above)

- CORRECTION: the entry above said "the router predicts Tier A's success, not which tier is right" and listed "a router
  that predicts which tier is right" as an option. That was wrong (Ashirbad pointed it out). The router's target IS the
  oracle decision: with the route rule "Tier A if Tier A will be right, else Tier B", a perfect Tier A predictor gives
  exactly the oracle, y_A + (1 - y_A) * y_B (J: 0.3883 + 0.2083 = 0.5967). Paper 3 already reports the oracle as the
  ceiling (RESULTS_FOR_PAPER E4). No new router is needed; the gap is the existing router's error.
- New script scripts/j4_e4_gap.py -> results/J4E4/oracle_gap.csv, results/J4E4/s_bins.csv (same 600 test clips; R3 =
  mean of its 5 seed scores; nothing fitted).
- Routing changes y_exec only on clips where the tiers disagree. J test: both right 203, A only 30, B only 125,
  neither 242 (P3: 67 / 145 / 48 / 340).
- Router quality on J test: AUC of s for Tier A's y_exec (parsed clips) R2 0.7790, R3 0.8233. On the disagreement clips
  the router ranks "A only" above "B only" with AUC R2 0.6527, R3 0.6896 (mean s: A only 0.4144 vs B only 0.2744, R3).
- But in every decile of s, Tier B is right at least as often as Tier A (J, R3: top decile A 0.8667 vs B 0.9000,
  A only 1 vs B only 3; s_bins.csv). So no threshold on s beats sending everything to Tier B: the best tau read off the
  test curve gives 0.5467 = Tier B alone (R2 and R3). With Paper 3's Tier B the same router found a gain (best test-curve
  y_exec 0.3550 R2 / 0.3583 R3 vs Tier A alone 0.3533) because there A only (145) outnumbered B only (48).
- What the router still buys with the fine-tuned Tier B: the top deciles are mostly "both right" (R3 deciles 9-10:
  96 of 120 clips), so routing them to Tier A saves LLM calls at a small y_exec cost (cost_curve.csv: escalated 0.6927
  -> y_exec 0.5347; 0.8497 -> 0.5413; 0.9990 -> 0.5467). The calibration cost has no time term, so it picks ~100%.
- Structural Tier B limit found in the 30 "A only" clips: Tier B's plan format stores slots as a JSON object
  {slot: value} (Paper 3's format; the fine-tune data keeps the first value per slot), so it cannot express a repeated
  slot name (e.g. currency_name = euros AND dollar). Gold plans with a repeated slot name: 14/600 test, 15/600 calib,
  1,152/40,493 train recordings. Tier B is right on 0 of them; Tier A is right on 5 (test) / 3 (calib), and those 5 are
  among the 30 "A only" test clips. Kinds of Tier B error on the 30: right intent, wrong slots 21; wrong intent 6;
  INVALID 3. Fixing the format (slots as a list of [name, value] pairs) means a new fine-tune: architecture change at L4,
  needs Ashirbad's approval.


## 2026-12-10: laptop CPU timings of the journal configuration + latency-aware E4 (demo step 3)
- GGUF on Kaggle (CPU, no GPU quota): notebook ashirbad2003/aria-gguf version 1, driver lab/kaggle_gguf.py, run
  1,739.9 s ("Successfully ran"). Base Qwen2.5-7B-Instruct downloaded, 4 shards matched the laptop SHA-256; LoRA merged
  in bf16 (278.8 s; RAM available 30.5 GB of 32.9 after merge); llama.cpp commit 3a4d30417d94d6856b60ea3fcf9d4817dd512c58,
  convert_hf_to_gguf.py --outtype bf16 (262.1 s), llama-quantize Q4_K_M (569.7 s). Versions: torch 2.11.0+cpu,
  transformers 5.18.0, peft 0.21.2, accelerate 1.15.0, python 3.13.18. pip printed dependency-resolver warnings
  (not errors); every step after them finished.
- Output qwen2.5-7b-ft-Q4_K_M.gguf, 4,683,073,632 bytes, SHA-256 3874f872f840e807ed130fa49bfee9f7616a3d93c429f6e6f1bf4e9aac521bc7;
  the laptop copy has the same SHA-256. Moved to D:/voice rag/models/qwen2.5-7b-ft-gguf/ (+ Modelfile: TEMPLATE {{ .Prompt }},
  stop <|im_end|> / <|endoftext|>, temperature 0, num_ctx 4096). ollama create aria-ft-7b (Ollama 0.40.21).
- Prompt check: models_ft/gguf/chat_template_check.json (from Kaggle; the browser saved it as .txt). System prompt
  SHA-256 matches data/ft/ft_meta.json; 3/3 renderings by apply_chat_template are byte-identical to the raw prompt
  j_latency.py sends (Ollama raw mode).
- New script scripts/j_latency.py (Paper 3 latency protocol: same 500 test clips, random.Random(42).sample; ASR
  1 worker x 4 threads, int8, beam 5, warm-up not counted). Power: on AC, best_performance throughout.
  - asr large-v3: 20-clip estimate mean 8.497 s, then 500 clips: mean 8.9323 s, p50 8.417, p95 15.3415 s/clip
    (Paper 3 small.en 1.8021). Model load 10.82 s. Transcript identical to the Kaggle GPU large-v3 cache on 432/500.
  - parse_features 1.6286 ms (p95 2.5511); route_R2 0.0169 ms; route_R3 0.1837 ms (p95 0.2472).
  - Tier B fine-tuned 7B Q4_K_M, 600 test-sample large-v3 transcripts, one call at a time, temp 0, num_predict 96:
    mean 3.6326 s, p50 3.5268, p95 5.1648 s/call; warm-up 12.44 s; mean prompt 130.0 tokens, output 24.5
    (Paper 3 prompt-only 7B: 6.922 s/call on 20 dev calls, ~3,157 prompt tokens).
  -> results/latency_journal.csv
- Q4 vs T4 fp16 answers (scripts/j_q4_score.py -> results/J4/tierb_q4_vs_t4.csv): identical 511/600. Correct-plan rate
  Q4 0.5367 [0.4917, 0.5764] vs T4 0.5467 [0.5041, 0.5871]; Q4 - T4 -0.0100 [-0.0263, 0.0050], p 0.296
  (only Q4 right 8, only T4 right 14). INVALID: Q4 7, T4 10.
- Latency-aware E4 (scripts/j4_e4_latency.py -> results/J4E4/latency_summary.csv, latency_curve.csv,
  latency_comparisons.csv, latency_inputs.json). Paper 3's formula: ASR + parse + route + escalated share x Tier B mean
  call (laptop means). J_lap = journal system with the laptop Q4 answers (calib taus from the T4 calib answers: no Q4
  calib run). New operating rule "esc_cap e": one global tau chosen on the 600 calib clips = highest calib y_exec with
  calib escalation share <= e (nothing fitted on test).
  - Paper 3 system (R2, system tau, risk, c_sf 5): y_exec 0.3033, escalated 0.5817, 5.830 s/command.
  - J_lap Tier A only 0.3883 at 8.934 s; Tier B only 0.5367 at 12.567 s.
  - J_lap R2 system tau risk: 0.5350, escalated 0.9767, 12.482 s. R3: 0.5337, 0.9167, 12.264 s.
  - J_lap R3 esc_cap 0.10 / 0.25 / 0.50 / 0.75: y_exec 0.4000 / 0.4400 / 0.4940 / 0.5283, escalated 0.0610 / 0.2057 /
    0.4580 / 0.6920, 9.156 / 9.681 / 10.598 / 11.448 s (per-clip Q4 times: 9.158 / 9.694 / 10.638 / 11.496 s).
    vs Tier B only: -0.1367 / -0.0967 / -0.0427 / -0.0083 (cap 0.75: CI [-0.0253, 0.0106], p 0.354).
  - J_lap vs J (Q4 vs T4 answers) at every operating point: |delta| <= 0.0100, no p < 0.1.
  - J_lap vs P3 at system tau: R2 +0.2317 [0.1887, 0.2718].
  - What the numbers say: large-v3 ASR (8.93 s) is now the largest stage; the Tier B call is 3.63 s. The router's
    range is therefore 8.93 s (no LLM) to 12.57 s (always LLM). At cap 0.75 (R3) it saves 30.8% of LLM calls and
    1.12 s per command with no significant y_exec loss against Tier B alone.


## 2026-12-10: J5, Tier A out-of-domain check (NO_PARSE when only function words matched)
- Scripts: scripts/j5_ood.py (dev choice, test once), scripts/j5_route.py (effect after routing),
  scripts/j5_svarah_lv3.py (large-v3 on 300 Svarah clips). Results in results/J5/. Routers NOT retrained.
- 8 variants compared on dev only (function words by spaCy POS or stop list; triggers of any intent or the predicted
  one; a filled slot counts as evidence or not). Choice rule fixed beforehand: highest mean dev out-of-domain NO_PARSE
  with dev in-domain y_exec loss <= 0.005 (the 0.005 limit is our own choice). Chosen: stop list, any intent, slot counts
  (dev loss 0.00472). The next one (predicted intent only) missed the limit at 0.00541.
- Test, once (results/J5/test.csv): SLURP 13,070 clips, rule fires on 917: 849 wrong plans stopped, 68 correct plans
  lost (Tier A y_exec 0.4035 -> 0.3983; loss 0.0052, slightly over the dev limit). Out of domain, NO_PARSE:
  held-out HR commands 0.0588 -> 0.5294 (n = 17), Svarah small.en 0.1467 -> 0.3787 (n = 3,142).
- So the rule is partial: 47% of the HR commands and 62% of Svarah still parse, because they contain a content word
  that is a SLURP trigger. Svarah is a proxy (no domain labels; some clips are assistant requests); HR n = 17 is small.
- After routing, E4 600 clips, laptop Tier B, taus kept fixed (results/J5/route_e4.csv): rule fires on 37/600 (Tier A
  right on 2, Tier B right on 10). y_exec change: esc cap 0.10 +0.0117 (R2, p 0.018) / +0.0097 (R3, p 0.022); cap 0.25
  +0.0033 / +0.0037 (n.s.); caps 0.50-0.75, brief and system taus within 0.002 (n.s., p >= 0.758). At those taus the
  router already sends these clips to Tier B.
- aria/tier_a.py: TierA.load(dir, ood_check=True) switches the rule on; OFF by default. Checked on the 13,070 test clips:
  switch = tested rule (0 differences), default = cached features (0 differences).
- PENDING: 300 Svarah test-half clips with large-v3 (cache/j5/svarah_lv3.jsonl, resumable), then re-run j5_route.py for
  Part 3 (share of out-of-domain speech Tier A would execute). Re-running also renames the tau = 0 rows to tau_0.

## 2026-12-11: J5 finished (Part 3, out-of-domain speech after routing)
- scripts/j5_svarah_lv3.py: 300/300 Svarah clips transcribed with large-v3 on the laptop; 298 pass the speech gate.
  scripts/j5_route.py re-run: Parts 1 and 2 give the same numbers as yesterday; Part 3 -> results/J5/route_svarah.csv.
- Tier A NO_PARSE on them 0.2114 -> 0.4329 with the rule.
- Share executed by Tier A, without -> with the rule: tau 0: 0.7886 -> 0.5671 (R2 and R3).
  R3 esc cap 0.10: 0.6174 -> 0.4584; 0.25: 0.3128 -> 0.2409; 0.50: 0.1168 -> 0.0846; 0.75: 0.0275 -> 0.0181.
  R2 esc cap 0.10: 0.6577 -> 0.4564; 0.25: 0.3792 -> 0.2584; 0.50: 0.1174 -> 0.0805; 0.75: 0.0604 -> 0.0336.
  brief / system taus: R2 0.0000 -> 0.0000; R3 0.0054 / 0.0040, unchanged.
- Reading: the router is the main out-of-domain defence; the J5 rule removes part of what it lets through at low
  escalation. Not measured: what Tier B answers on these clips. Svarah is a proxy (no domain labels).
- J5 DONE.

## 2026-12-11: results page with all charts; Paper 3 baseline corrected
- scripts/j_report.py + j_report_template.html -> results/figures/journal_report.html (one offline file). Chart and table
  values come from the result files; run times of the Kaggle sessions come from this log. Checked at desktop and phone width.
- CORRECTION: the E4 and latency entries of 2026-12-10 headline Paper 3 at 0.3033 (R2) / 0.3063 (R3). Those are the
  per-risk-class system tau. Paper 3's own chosen configuration is R2 + 7B with ONE global system tau (c_sf 5): 0.3550
  [0.3152, 0.3948], 12.67% escalated, 2.681 s (aria_p3 RESULTS_FOR_PAPER E4b, same rows in J4E4/latency_summary.csv).
  Like for like at that rule: P3 0.3550 -> P3+ft 0.4850 (+0.1300 [0.0927, 0.1678]) -> J 0.5467 (+0.0617 [0.0329, 0.0893]);
  J - P3 +0.1917 [0.1477, 0.2288]; laptop Q4 0.5367 at 12.567 s. The fine-tuned systems escalate 100% there.
  The old rows are valid results of a different threshold policy; use the chosen configuration as the headline.
- Also note: E4 large-v3 transcripts are Kaggle's (laptop int8 gave the same text on 432/500), and the J_lap taus were
  chosen on calib with the T4 answers (no Q4 calib run).

## 2026-12-20: E-A to E-D before any writing (Ashirbad: "first complete code, pipeline, deployment... then paper")
- Decisions taken (paper/JOURNAL_PLAN.md): D2 all four corpora get the journal configuration; D3 real execution goes to
  Paper 4; D4 no retraining of Tier B; D5 the label is called plan correctness (y_plan) in the paper. D1 (journal) later.
- Code (all backward compatible):
  - scripts/ft_infer.py: sets test_all / calib_all (every clip of the split that passes the speech gate:
    13,070 test, 10,125 calib) and --sort-length. Both 600-clip samples lie inside these sets (checked: 600/600 each).
  - scripts/run_asr_gpu.py: --ext-to, --out-dir.
  - scripts/e5_snr.py: GPU / large-v3 mode (--model --device --compute --gpus --tag --remap-to --ext-map --out-dir);
    the mixing code is unchanged and still runs in memory.
  - scripts/tierb.py run --asr large-v3 (E-B).
  - New: lab/kaggle_journal.py + .ipynb (E-A then E-C, independent parts, resumable);
    scripts/build_ec_kit.py; scripts/ea_full_system.py; scripts/ed_tierb_errors.py; scripts/ed_leakage_audit.py.
- Kaggle inputs (to be uploaded by Ashirbad as ONE private dataset "aria-journal-ec"):
  - D:/voice rag/aria_ec_kit.zip: 154,319,717 B, 80 files; 23,211 SLURP test+calib transcripts; Timers 2,151,
    STOP 5,003, Svarah 6,656 clip lists.
  - D:/voice rag/aria_ec_audio.zip: 1,551,843,956 B from 2,753,711,662 B of WAV.
    - 14,945 files, of which 14,805 were converted to FLAC and verified equal to the WAV sample by sample.
    - 140 multi-channel RIR files were kept as WAV (the first build stopped on one of them: libsndfile "Format not
      recognised"; now caught, with a .wav fallback in e5_snr.py / run_asr_gpu.py).
- Checks on the laptop:
  - Noisy audio rebuilt from the pack vs from the original files: 20/20 identical arrays (4 clips x 5 conditions,
    one with a WAV-kept RIR).
  - small.en transcripts from pack FLAC vs original WAV: 6/6 identical text, avg_lp and min_lp (2 clips each of
    Timers, STOP, Svarah).
  - scripts/ea_full_system.py --sample reproduces results/J4E4 for system J: Tier A 0.3883, Tier B 0.5467,
    oracle 0.5967, R2 system global 0.5467 / risk 0.5450, R3 system risk 0.5437, R3 caps
    0.4007/0.4457/0.4987/0.5347, R2 caps 0.4033/0.4400/0.4850/0.5233.
- E-B started on the laptop: qwen2.5:7b-instruct (frozen prompt v3) on the large-v3 transcripts of the 600 test, then
  600 calib sample clips -> cache/tierb/slurp[_calib_]qwen2.5-7b-instruct@large-v3.jsonl. Log: cache/tierb/eb_run.log.
  It ran at 9.1 s/call while other jobs shared the CPU.
- E-D done so far:
  - results/ED/tierb_errors.csv (error classes per answer file).
    - Fine-tuned 7B, large-v3, T4, 600 test clips: correct 328, invalid 10, wrong intent 103, repeated-slot gold 13,
      missing slot 45, extra slot 31, wrong value 51 (23 with partial word overlap), mixed 19.
    - 14 of the 600 gold plans repeat a slot type.
  - results/ED/leakage_audit.csv. Normalised gold text of the evaluation clip also present in train text:
    - SLURP: test 74/13,078 clips (16/2,974 utterances); calib 128/10,133. Speakers also in train: 136 of 142
      test speakers.
    - The LLM fine-tuning inputs contain 175/13,078 SLURP test clip texts (28 utterances).
    - Timers: test 36/240, calib 71/345; speakers also in train: 0.
    - STOP router split: train/calib/test share 0 utterances (1 identical text between router train and test).
      STOP official train text contains 206/999 router-test clip texts (60/442 utterances).
- Kaggle session 1, notebook aria-journal-ec-run (run 385304211, GPU T4 x2), dataset aria-journal-ec (private;
  Kaggle unpacked both zips):
  - E-A FAILED at the smoke test after 221 s: ft_infer.py called make_tierb("slurp", "ft", "main"), which also builds
    the prompt from TRAIN manifest examples. To keep the kit small I had included only the test+calib manifest rows,
    so rng.sample raised "Sample larger than population". My mistake; no answers were produced.
  - The driver continued with E-C as designed. Whisper precheck passed on both GPUs (as installed).
    E-C Timers: 2,151/2,151 clips, 0 errors, 762.1 s; STOP and Svarah followed.
- Fix:
  - ft_infer.py builds the plan schema directly with build_plan_schema(domains/slurp, allow_clarify=True,
    per_intent=True). That is the exact second value of make_tierb; checked identical, 47,532 bytes of JSON.
  - lab/kaggle_journal.py: ARIA_PARTS env (E-A only).
  - Tested on an unpacked copy of the uploaded kit + patch: schema built, 13,070 / 10,125 inputs, validator OK.
  - Patch dataset aria-journal-ec-patch (private, 9,783 B: ft_infer.py + kaggle_journal.py) uploaded through the
    pane.
  - Session 2: notebook aria-journal-ea-run (run 385312140, GPU T4 x2) with inputs aria-journal-ec +
    aria-journal-ec-patch, running ARIA_PARTS=E-A. Kaggle allowed it in parallel with session 1.
    Cell 1 printed "fixed: True".

## 2026-12-20 19:20-19:45 — Kaggle outputs downloaded; E-A whole-population study

- Ashirbad downloaded both outputs to Downloads:
  - results.zip (770,697 B): session 2 (E-A).
  - "results 1.zip" (4,082,111 B): session 1 (E-C).
- Unpacked into cache_kaggle/dl_ea and cache_kaggle/dl_ec, then copied (cp -n, nothing overwritten) into:
  - cache_kaggle/tierb/slurp_{test,calib}_all_qwen2.5-7b-ft@large-v3.jsonl
  - cache_kaggle/journal_out/asr_large-v3/{timers,stop,svarah}.jsonl
  - cache_kaggle/journal_out/asr_e5_large-v3/{snr20,snr10,snr5,snr0,rir}.jsonl
  - Summaries: cache_kaggle/journal_summary_{ea,ec}.json.
- Integrity: every file has rows = unique ids = expected count and 0 unparsable lines:
  - test_all 13,070; calib_all 10,125; Timers 2,151; STOP 5,003; Svarah 6,656; each noise condition 1,000.
- E-A (session 2, 2x T4; torch 2.11.0+cu130, transformers 5.18.0, peft 0.21.2, accelerate 1.15.0, Python 3.13.16):
  - Run time 7,505.3 s.
  - test_all: 13,070 answers (PLAN 12,916, INVALID 115, REFUSE 39), 0.3216 s/item.
  - calib_all: 10,125 answers (PLAN 9,975, REFUSE 15, INVALID 135), 0.3230 s/item.
- E-C (session 1, 2x T4; faster-whisper 1.2.1, ctranslate2 4.8.2, fp16):
  - Timers 2,151 clips, 762.1 s.
  - STOP 5,003 clips, 1,736.8 s (1.3781 s/item).
  - Svarah 6,656 clips, 2,581.9 s.
  - SLURP audio download 1,022.8 s.
  - Noise 5 x 1,000 clips, 1,605.8 s.
  - 0 errors in every step.
- scripts/ea_full_system.py (whole population, taus on the whole calibration split; log results/ea_full_system_log.txt):
  - test 13,070 clips (no parse 197): Tier A only 0.4035 [0.3819, 0.4247]; Tier B only 0.5800 [0.5614, 0.5981];
    oracle 0.6281 [0.6085, 0.6457]. Calibration: Tier B 0.5626.
  - Answers on the 600-clip samples, whole run vs sample run:
    - test: 598/600 identical raw answers, 600/600 identical y_plan (0.5467 both).
    - calib: 598/600 identical raw answers, 600/600 identical y_plan (0.5367 both).
  - R3 system c_sf 5, risk: 0.5804 [0.5616, 0.5979] at 0.9217 escalation; vs Tier B only +0.0004
    [-0.0021, 0.0031], p 0.768.
  - R3 system, global: 0.5799 at 0.9189 escalation.
  - R2 system, global: 0.5800 at 0.9985 escalation.
  - Escalation caps (one global tau):
    | cap | R2 y_plan | R2 escalated | R3 y_plan | R3 escalated |
    |---|---|---|---|---|
    | 0.10 | 0.4208 | 0.1008 | 0.4243 | 0.0873 |
    | 0.25 | 0.4456 | 0.2055 | 0.4639 | 0.2294 |
    | 0.50 | 0.5085 | 0.4762 | 0.5269 | 0.4860 |
    | 0.75 | 0.5599 | 0.7269 | 0.5734 | 0.7344 |
  - R3 cap 0.75 vs Tier B only:
    - y_plan -0.0066 [-0.0123, -0.0008], p 0.018.
    - escalation -0.2656.
    - wrong plans +0.0079 [0.0023, 0.0135].
  - R3 vs R2 at cap 0.75: +0.0135 [0.0077, 0.0197], p 0.000.
  - Cost sweep c_sf 1-20: the system tau does not move. R2 0.86 for every c_sf; R3 global mean 0.808. No-action
    (Tier B refuse/invalid) is only 0.0118 (R2) / 0.0116 (R3 risk) of clips, so minimising c_sf*wrong + no-action is the same as
    maximising y_plan for any c_sf.
  - Wrong executed write-class plans (wrong_write): Tier A only 0.3133, Tier B only 0.2192, R3 cap 0.75 0.2213.
  - Oracle gap (test, 13,070): both tiers right 4,646; only Tier A 628; only Tier B 2,935; neither 4,861.
- Bug found and fixed while reading the output (reporting only, no reported number changes):
  - In j4_e4_system.py, eb_factorial.py and ea_full_system.py the oracle row copied every Tier B per-clip metric and
    replaced only y_plan. Its wrong / no-action / escalation columns (and in J4E4, their CIs) were therefore Tier B's
    values. Every comparison and every doc quote uses only the oracle y_plan, which was correct.
  - Fix: j4_e4_system.oracle_pc(), with only sys_exec defined and every other metric NaN (blank). e4_replay.py already
    blanked them.
  - Re-ran all three scripts. A cell-by-cell diff of every CSV in results/J4E4, EB and EA against the copies saved
    before the fix: only the oracle rows changed (J4E4/summary 4 rows, EB/factorial 4 rows, EA/summary 1 row).
- scripts/ed_tierb_errors.py now includes the whole test set: fine-tuned 7B, large-v3, T4, 13,070 clips:
  - correct 7,581 (= 0.5800, matches Tier B only above); refuse 39; invalid 115.
  - wrong intent 2,151; repeated-slot gold 272; missing slot 916; extra slot 545.
  - wrong value 977 (485 with partial overlap); mixed 474.
- E-C chain (scripts/ec_make_run.py, then scripts/ec_run_all.sh):
  - Attempt 1 failed at build_features: runs/lv3_ec/results/checks did not exist (Paper 3's build_features writes
    there without mkdir). Logs kept as log_ec_*_attempt1.txt.
  - ec_make_run.py now creates results/{checks,E1,E2,E3,E5}.
  - Attempt 2 started 19:32.
- Demo thresholds (seed-42 R3 bundle, from results/EA/taus.json): cap75 0.56, cap50 0.29, system 0.69 (global).

## 2026-12-20 19:32-20:35 — E-C analyses on large-v3, J5 in the whole-population study, deployment check

### E-C: Paper 3's analysis steps on the large-v3 transcripts (runs/lv3_ec)
- Command: bash scripts/ec_run_all.sh (attempt 2). All 9 steps exit 0. Times:
  - features 16 s; router_timers 90 s; router_stop 107 s; timers_cv 92 s; router_stats 347 s
  - snr_eval 19 s; transfer 4 s; nested 588 s; accent 7 s
- Added for parity with Paper 3: crossfit_train.py timers (8 s), then train_router.py timers --crossfit (86 s), then
  router_stats.py again (409 s, includes the crossfit rows). Then wer.py in runs/lv3_ec (40 s).
- scripts/ec_compare.py puts every Paper 3 (small.en) value next to the large-v3 value: results/EC/compare_*.csv. Nothing
  is recomputed there. All keys are on both sides, except 3 Paper 3-only rows in E3/order.csv (STOP gold parses and
  HR, which do not depend on the recogniser).
- scripts/ec_wer_paired.py: paired WER on the same clips (bootstrap seed 42, 1,000 resamples; Timers by speaker,
  STOP and Svarah by clip since their manifests have no speaker id) -> results/EC/wer_paired.csv:
  | corpus | clips | small.en | large-v3 | large-v3 - small.en | p |
  |---|---|---|---|---|---|
  | Timers (all splits) | 2,151 | 0.0732 [0.0603, 0.0868] | 0.0676 [0.0606, 0.0755] | -0.0056 [-0.0156, 0.0036] | 0.242 |
  | Timers test | 240 | 0.0811 | 0.0619 | -0.0192 [-0.0668, 0.0176] | 0.49 |
  | STOP test | 5,003 | 0.0457 [0.0430, 0.0485] | 0.0326 [0.0303, 0.0348] | -0.0131 [-0.0152, -0.0110] | 0.000 |
  | Svarah | 6,656 | 0.0945 [0.0905, 0.0985] | 0.0705 [0.0669, 0.0739] | -0.0240 [-0.0269, -0.0210] | 0.000 |
  - Check: Svarah small.en 0.0945 equals Paper 3's E5/accent_features.csv.
- Routers (test, y_exec label, lambda 1; R0-R2 seed 42, R3 mean of 5 seeds), small.en -> large-v3:
  - STOP (999 test clips): R0 0.7443 -> 0.7428, R1 0.7356 -> 0.7442, R2 0.7853 -> 0.7944, R3 0.8579 -> 0.8637 AUC.
    On large-v3: R1 vs R0 +0.0014, p 0.77; R2 vs R1 +0.0504 [0.0255, 0.0787], p 0.000;
    R3 vs R2 +0.0690 [0.0323, 0.1090], p 0.000 (utterance bootstrap).
  - Timers (240 test clips, 24 negatives, positive rate 0.90): R0 0.9276 -> 0.8827, R1 0.9716 -> 0.9076,
    R2 0.9763 -> 0.9041, R3 0.9743 -> 0.9372 AUC. Crossfit variant: R3 0.9716 -> 0.9400.
  - Timers 5-fold CV (timers_cv_summary): R0 0.8929 -> 0.8805, R1 0.9241 -> 0.8800, R2 0.9223 -> 0.8907,
    R3 0.9527 -> 0.9494. R0 -> R1 gain +0.0312 -> -0.0006; R2 -> R3 gain +0.0304 -> +0.0587.
  - SURPRISE: on Timers the global acoustic features add nothing with large-v3 (R1 = R0 in CV). R3 holds up: it
    stays within 0.0033 AUC of the small.en R3 in CV.
- E5 noise: 1,000 SLURP test clips. The routers are the large-v3 SLURP routers (runs/lv3_full), not retrained.
  The small.en side is Paper 3's routers on small.en.
  | condition | WER small.en | WER large-v3 | Tier A y_exec small.en | large-v3 | R3 AUC small.en | large-v3 |
  |---|---|---|---|---|---|---|
  | clean | 0.2131 | 0.1449 | 0.397 | 0.441 | 0.7947 | 0.8120 |
  | 20 dB | 0.2365 | 0.1584 | 0.376 | 0.418 | 0.7976 | 0.8225 |
  | 10 dB | 0.3091 | 0.1946 | 0.347 | 0.398 | 0.8222 | 0.8133 |
  | 5 dB | 0.3555 | 0.2390 | 0.323 | 0.378 | 0.8198 | 0.8207 |
  | 0 dB | 0.4522 | 0.3264 | 0.283 | 0.350 | 0.7962 | 0.8336 |
  | RIR | 0.2948 | 0.1907 | 0.348 | 0.402 | 0.7896 | 0.8166 |
  - R2 AUC on large-v3: 0.7522 / 0.7552 / 0.7575 / 0.7622 / 0.7765 / 0.7595 (clean, 20, 10, 5, 0 dB, RIR).
- E5 transfer (STOP held-out 999 clips), SLURP-trained vs STOP-trained, large-v3: R1 0.6738 vs 0.7442;
  R2 0.7104 vs 0.7944; R3 0.7471 vs 0.8577 AUC.
  - SLURP R3 on STOP at its own tau: silent failures 0.1151 (small.en 0.1111); STOP-trained R3 0.0280.
- E5 accent (large-v3):
  - WER: Svarah 0.0705, SLURP test headset 0.1048, far-field 0.1704.
  - Mean min_lp: Svarah -0.6649, headset -0.5780.
  - AUC of a feature predicting a correct transcript, small.en -> large-v3: min_lp on Svarah 0.7454 -> 0.7043; avg_lp
    on Svarah 0.5516 -> 0.4972; min_lp on headset 0.7556 -> 0.7468.
- E3 nested (STOP test, 5,003 clips, 806 gold-nested; detector k 100, theta 5.0, dev edge F1 0.5705 as in Paper 3):
  - From large-v3 text: structure recovered for 0.1998 of the gold-nested clips (gold text, same clips: 0.1985).
  - Executed correctly: spoken order 0.0, dependency order 0.1998.
  - Spoken order differs from dependency order for 0.9739 of predicted-nested commands (460 predicted nested).
- WER per split (runs/lv3_ec/results/asr/wer.csv): SLURP test 0.1390 (13,078 clips; headset 0.1048, far-field 0.1704),
  Timers test 0.0619, STOP test 0.0326, Svarah 0.0705.

### E-A with the J5 out-of-domain check (the deployed configuration)
- ea_full_system.py --j5 (new option) uses TierA.load(..., ood_check=True), the code path the demo runs.
  - The check fires on 917 test and 658 calib clips. Taus are chosen on calib with the check on.
  - Writes results/EA_j5/.
- Also new: both runs save per_clip.npz; scripts/ea_j5_diff.py gives paired on-vs-off results
  (results/EA_j5/j5_on_vs_off.csv).
- Re-running the plain version (check off) after these code changes reproduced every results/EA CSV
  (cell-by-cell diff: identical).
- Check on vs off, test 13,070:
  - Tier A only: y_plan 0.4035 -> 0.3983 (-0.0052 [-0.0079, -0.0027]); wrong executions 0.5814 -> 0.5164
    (-0.0650 [-0.0760, -0.0544]); wrong write-class executions 0.3133 -> 0.2880.
  - R3 cap 0.10: 0.4243 -> 0.4305 (+0.0062 [0.0008, 0.0114], p 0.012).
  - R3 cap 0.25: 0.4639 -> 0.4663 (p 0.158). R3 cap 0.50: 0.5269 -> 0.5275 (p 0.49).
  - R3 cap 0.75: 0.5734 -> 0.5726 (p 0.284; escalation 0.7344 -> 0.7382).
  - R3 system global: 0.5799 -> 0.5796 (p 0.296).
  - Oracle 0.6281 -> 0.6252.
- Seed-42 R3 taus are identical with the check on and off: cap75 0.56, cap50 0.29, system 0.69.
  aria/pipeline_journal.py now reads results/EA_j5/taus.json.

### Deployment check (demo server, journal configuration, laptop CPU)
- Switched the running server (app/server.py, aria_p3 venv) to the journal configuration. Whisper + Tier A + router
  ready after 21 s, aria-ft-7b ready after 42 s. Free RAM before the switch: 6.54 GB of 15.63.
- scripts/demo_check.py: all 24 demo clips through /api/run_clip at cap75 -> results/deploy/demo_check.{csv,json}.
  - 0 errors; 24/24 pass the speech gate; 5 routed to Tier A, 19 to Tier B.
  - Live transcript identical to the Kaggle fp16 transcript on 20/24. Mean |s live - s offline| on those 20 is
    0.0112 (int8 CPU vs fp16 GPU word probabilities).
  - Escalated clips: live Q4 plan equal to the T4 fp16 plan on 17/19.
  - Correct plans: 13/24 (Tier A alone 5/23).
  - Time per command:
    | stage | n | mean | p50 | p95 |
    |---|---|---|---|---|
    | ASR (s) | 24 | 9.0082 | 8.8525 | 10.0874 |
    | Tier B (s) | 19 | 3.6821 | 3.592 | 5.0883 |
    | total (s) | 24 | 11.9373 | 12.287 | 13.8445 |
  - One clip (audio-1494513059) was sent to Tier B by the J5 check (no score), as designed.
- Microphone path (/api/run_audio): a 44.1 kHz stereo WAV of clip audio-1492784702-headset was resampled to
  2.56 s at 16 kHz. Result: "What are the top stories on CNN?", s 0.8434 >= tau 0.56, Tier A, news_query
  (media_type cnn), total 8.957 s.
- Browser (built-in pane): the journal page renders L1-L4. "turn down lights": Tier A, s 0.90, correct, total 8.60 s.
  No console errors.
- app/static/index.html: the "~" approximations in the notes are replaced by the measured values, each with its source:
  - Paper 3 E4 system_tau_test: 12.67% / 95.67% escalated.
  - latency.csv: small.en 1.8021 s/clip. tierb/latency_dev_v3.csv: 7B v3 6.922 s/call.
  - latency_journal.csv: large-v3 8.9323 s/clip, Q4 ft 7B 3.6326 s/call.
  - EA_j5: cap75 0.5726 / 73.82%, cap50 0.5275 / 49.41%, system 0.5796 / 91.97%.

## 2026-12-20 20:25-20:35 — Demo simplified (Ashirbad: no Paper 3 button, no clip list)
- app/static/index.html:
  - Removed the Paper 3 / Journal switch and the "SLURP test recordings" list (plus its CSS and JS).
  - The page now offers: Record (microphone), the threshold rule (cap 75% / cap 50% / system tau) and the L1-L4 result.
- app/server.py: journal configuration only.
  - The Paper 3 pipeline, /api/config and /api/audio are removed.
  - Paper 3's prompt-only 7B is unloaded from Ollama at start, so only aria-ft-7b is in RAM.
  - Kept as API only (nothing on the page): /api/clips and /api/run_clip, which scripts/demo_check.py uses.
- run_demo.bat comment updated.
- Restarted the server: ready in 32 s.
  - Microphone endpoint (44.1 kHz stereo WAV): "What are the top stories on CNN?", Tier A, news_query, 8.099 s.
  - Clip API (audio-1495733337): Tier A, y_exec 1, 7.977 s.
  - /api/config and /api/audio return 404. No console errors.
- The built-in browser pane blocks the microphone. Live voice needs Chrome or Edge at http://127.0.0.1:8766.
- 20:40 Idle-view polish (app/static/index.html; backup of the previous page in the session scratchpad):
  - The empty main panel now shows the four stages L1-L4 with what each does and its laptop mean time, from
    results/latency_journal.csv: ASR 8.9323 s, parse + features 1.6286 ms, route R3 0.1837 ms, Tier B 3.6326 s/call.
  - A footer line: 60 intents in 18 SLURP domains (counted from the train split of data/manifests/slurp.jsonl).
  - The Record button is larger and full width, the Space key starts and stops recording, and the elapsed time shows
    on the button.
  - The threshold buttons are on one row. Each note is split into a description plus a stats line:
    - cap75: correct plans 0.5726, LLM 73.82%.
    - cap50: correct plans 0.5275, LLM 49.41%.
    - system: correct plans 0.5796, LLM 91.97%.
    - Reference: LLM for every command 0.5800; Tier A only 0.3983 (all from results/EA_j5/summary.csv, R3, J5 on).
  - Fixed a horizontal overflow (main column now minmax(0, 1fr)): at 1900 px the page is 1885 px wide, the stage row
    980 px, and all three status chips are visible.
  - A clip still renders L1-L4 after the change (Tier A, s 0.90). No console errors.
- 20:45 Ashirbad approved the demo as it is now. Next session (21 Dec 2026): journal paper writing.

## 2026-12-22 — Journal paper: drafting set-up and Section 1 (Introduction)
- Tooling in paper/ (README.md there): tools/build_docx.js (markdown -> Word, docx npm 9 installed locally in
  paper/tools), tools/check_numbers.py (NUMBERS.csv ledger), tools/similarity_check.py (8-word overlap), tools/render_pdf.ps1
  (Word -> PDF), tools/pdf_pages.py (PyMuPDF, added to the journal .venv). refs.json, meta.json.
- References for Section 1 checked at source (web-fetch, 2026-12-22): 11 pages read directly, van der Aalst 2018 via
  Crossref (Springer page needs a login). Own papers: Paper 2 title/authors from the AUTOCOM deck (IEEE details pending);
  Paper 3 from the ICACDS camera-ready and copyright form (volume "Advances in Computing and Data Sciences", CCIS; volume
  number, pages and DOI pending).
- Section 1 drafted (src/01_introduction.md) with Table 1; Sections 2-9 are placeholders so cross-references resolve.
  - check_numbers: 35 ledger rows, all equal to their sources; 0 unsourced numbers.
  - similarity_check: 0 shared 8-word runs with Paper 3 (camera-ready, v6, v2), the thesis (3 versions), the two
    Dissertation-I reports and the Paper 2 deck.
  - Build: 0 warnings; Word renders 7 pages (A4, 12 pt, 1.5 spacing); Section 1 main text 1,437 words incl. RQ and
    contribution lists (plan budget about 1,100).
- Correction to JOURNAL_PLAN's thesis sentence: on the whole test set the fallback is right more often than the parser
  in 9 of 10 R3 score deciles, not all 10; in the top decile the parser leads by 0.31 points (results/EA/s_bins.csv).
- The system numbers in Section 1 are the J5-off run (results/EA), i.e. the parser as in Paper 3; the J5 check's effect
  is reported under RQ5.
- 2026-12-22 later: Section 2 (Related work) drafted, src/02_related_work.md, 7 subsections + Table 2 (routing systems
  compared). 39 new references, each checked at source (arXiv/ACL/PMLR/USENIX pages, Crossref and Semantic Scholar
  records; 10 Crossref lookups first hit HTTP 429 and were re-checked one at a time). Claims about each work are
  limited to what its abstract or record says. refs.json now has 53 entries, 52 cited.
  - Still to complete: Paper 2 IEEE details; Paper 3 CCIS volume/pages/DOI; Geifman & El-Yaniv NeurIPS record; page
    numbers for Zadrozny & Elkan and DolphinAttack; Edu et al. journal year/issue and printed subtitle.
  - Name check needed: Paper 3's reference list calls AUTOCOM the "4th International Conference on Automation and
    Computing", the AUTOCOM-26 deck says "Automation and Computation"; refs.json uses the deck's wording for now.
  - check_numbers OK (35 rows, 0 unsourced); similarity 0 shared 8-word runs (one run, heading + Jiang's survey title,
    reworded); build 0 warnings; Word renders 13 pages; main text 2,862 words (S1 1,437 + S2 about 1,425).
  - Builder: journal article numbers, SSRN preprint type, no comma after a title ending in "?" or "!".
- 2026-12-22: Ashirbad confirmed the AUTOCOM name: 4th International Conference on Automation and Computation (Paper 3's published reference list has 'Computing'; cannot be changed there).
- 2026-12-22 later: Sections 3 (Problem formulation) and 4 (The system) drafted.
  - S3: notation, plan-correctness label (eq. 1), route rule (eq. 2), outcomes and costs, the routing condition
    P_A >= P_B + (1 - c_n/c_w) q_n - (lambda/c_w) t_B (eq. 3), and the three threshold rules (parser-only, system, cap),
    each checked against the code (aria/router_p3.choose_tau, scripts/j4_e4_system.system_tau, j4_e4_latency.cap_tau:
    grid 0..1 step 0.01, ties -> lowest tau).
  - S4: Figure 1 redrawn (paper/figures/fig1_architecture.py; the script fails if any label leaves its box), L1-L6
    and the privacy boundary. Facts taken from code and run records: lexicon.json (k 100, min count 5), schema.json
    (60 intents, required fraction 0.9), router_p3.py (1,132 parameters), ft_qwen2.5-7b-ft.json (rank 16, step 900,
    84.9 min, dev loss 0.0804), ft_meta.json, pipeline_journal.py (96 tokens), j5_ood.py (rule choice).
  - Stated plainly: L6 result verifier not implemented; fine-tuned Tier B is not grammar-constrained (validator only);
    the JSON plan cannot repeat a slot type.
  - Checks: 57 ledger rows, 0 unsourced; 0 shared 8-word runs (9 overlaps found and reworded); build 0 warnings;
    Word 19 pages; main text 5,337 words. Copy: paper/ARIA_journal_draft_S1-S4_2026-12-22.docx.

## 2026-12-22 evening: code published to the public GitHub repo ashirbad2003-jpg/aria

- Ashirbad asked for everything to go in the public `aria` repo (not a separate private one). Before this the repo held
  only a README and 5 images (one commit, 29 Nov), and no project folder was under version control.
- Clone: `D:\voice rag\aria_github` (new folder; nothing written into aria_p3). Copy script:
  `scripts/sync_github.py` (`--dry-run` to list and scan; `--with-paper` adds paper/). It copies aria_p3 -> `paper3/`
  and aria_journal -> `journal/`, skipping .venv, lab_kit (Ollama blobs 6.6 GB), models_ft, runs, cache*,
  data/manifests, data/ft, CLAUDE.md, .env*, *.jsonl/.parquet/.npz/.zip, files over 20 MB; R3 router .pt files in
  domains/ are kept (about 7.5 kB each).
- Scan of the selected files: 0 secret-pattern hits; the email-like matches were file names containing "@" and one
  example.com test address. 17 files mention Claude (lab runbooks and kit messages); left as they are.
- Commit 9fd4dee pushed to main: 557 copied files + .gitignore + README (ICACDS paper added, "Automation and
  Computing" corrected to "Automation and Computation", folder guide, data licence note). GitHub shows 564 files.
  Repo description updated (no longer says "Code private").
- Not published: journal/paper (manuscript drafts), waiting for Ashirbad's decision.
- To update later: run `scripts/sync_github.py`, then in `D:\voice rag\aria_github`: git add -A, commit, push
  (git rm any file the script lists as no longer selected).
- Later the same evening: Ashirbad asked to remove Claude from the repo's contributors. Local history rewritten with
  git filter-branch (msg-filter drops the "Co-Authored-By: Claude" line): b5acfa7 -> 534fbb4, 9fd4dee -> 8410b7a; file
  tree unchanged (8c96dbe). Publishing it needs a force push, which auto mode does not allow me to run, so Ashirbad
  runs it. 9 more of his repos have the same trailer (site 4 commits, profile 2, geomind 1, desk-pets-demo 1,
  stepwise-dsa-demo 1, attention-placement 1, weather-dqi-audit 1 of 3, desk-pets 2 of 3, stepwise-dsa 98 of 98);
  not touched yet.
- Ashirbad ran the aria force push (GitHub main = 8410b7a, no Claude trailer). He then asked for "Computation"
  everywhere and the same rewrite in all repos.
  - Site (Desktop/portfolio): index.html fixed; CV rebuilt from Desktop/cv/cv.html (fixed there too) with Edge
    headless, phone number left out of the site copy as before; text diff vs the old PDFs = only the conference name;
    2 pages. Commit e933887 (before the rewrite).
  - Claude co-author line removed by filter-branch in 9 repos (site and desk-pets in their Desktop clones, the other 7
    cloned to C:\Users\ASHIRBAD SAI\github_rewrite): 0 trailers left, file trees unchanged. Force push left to Ashirbad.
  - Not changed (submitted or plagiarism-checked): the Paper 3 versions and ICACDS camera-ready (reference 7 says
    "Automation and Computing"; fix at Springer proof stage), the Dissertation-I thesis and report, old CV PDFs
    without a source (Desktop/Ashirbad_Sai_CV_from_Drive.pdf, Downloads/Ashirbad_Sai_CV_PhD.pdf).

## 2026-12-25: journal Section 5 (experimental setup) drafted
- New script scripts/ed_corpus_table.py -> results/ED/corpus_table.csv (Table 3): recordings, utterances, speakers,
  hours (sum of manifest dur_s) per corpus x part. Check: SLURP train has 9,209 utterances, the number the parser and
  the fine-tuning data use. STOP utterances = distinct utt_key (train text 100,085 of 120,929 rows; dev text 15,153).
  Svarah: 19 primary languages, no speaker ids.
- Facts checked in code while writing: SLURP calibration = 20% of train slurp_ids (build_manifests.py), Timers
  calibration = 20% of train speakers; STOP router split 60/20/20 by utterance (stop_split.py); STOP 5,003 clips sampled
  by utterance within domain (make_asr_plan.py); the 600 sample is drawn from the parsed + gated Paper 3 test population,
  equal numbers per R2 raw-score decile (tierb.py); router population = gate pass and parsed (train_router.py);
  bootstrap clusters slurp_id / utt_key / Timers normalised sentence (router_stats.py); p = 2 x min tail share, so
  with 1,000 resamples the smallest non-zero p is 0.002 and "no resample crossed zero" is written as p < 0.002.
- Correction found: the parser lexicon files are identical to Paper 3's (same version hashes) and their k and ranking
  statistic were tuned on dev text in Paper 3 (aria_p3/results/tierA/*_k_tuning.csv): k = 100 SLURP, 200 STOP,
  3 Timers. Section 4 said "top 100 lemmas" for all corpora; now says "for SLURP" and points to Section 5.
- Figure 2 (paper/figures/fig2_protocol.py): which part is fitted on which split; label-overflow check passes.
- References added after checking at source: Snyder et al. 2015 MUSAN (arXiv 1510.08484) and Ko et al. 2017
  (ICASSP, pp. 5220-5224, DOI 10.1109/ICASSP.2017.7953152, via Crossref).
- Checks: 137 ledger rows, 0 unsourced (78 new rows for S5; checker now ignores the name "SHA-256"); 0 shared 8-word
  runs after rewording 11 overlaps with the ICACDS camera-ready and the thesis; build 0 warnings, 4 tables, 2 figures,
  main text 6,697 words; Word 24 pages. Builder change: captions get keepLines so a long caption is not split across
  pages. Copy: paper/ARIA_journal_draft_S1-S5_2026-12-25.docx.
- sync_github.py now also copies the small id lists in data/manifests (sample ids, STOP router split, ASR and noise
  plans), which Table 4 says are released; *.jsonl manifests and _durations.json stay out.
- 2026-12-25: Ashirbad ran the force push for the other 9 repos (from Git Bash). GitHub check: 0 "Co-Authored-By:
  Claude" lines left in all 9 (site 5 commits, profile 2, geomind 1, desk-pets-demo 1, stepwise-dsa-demo 1,
  attention-placement 1, weather-dqi-audit 3, desk-pets 3, stepwise-dsa 98). Pages rebuilt; the live site says
  "Automation and Computation" and the live CV PDF has the same SHA-256 as the rebuilt local copy.

## 2026-12-25: review of journal Sections 1-5 and fixes
- Review workflow (6 reviewers: EmergIN coverage, accuracy against code/results, consistency, language, references,
  layout; each checked by a second, adversarial agent): 165 findings, 32 major; 1 refuted. Review data:
  scratchpad review.json (not kept in the repo). Note: D:\voice rag\cmt1-3.pdf are ICACDS emails; the EmergIN reviews
  are in "Conference Management Toolkit - View review.pdf".
- Accuracy fixes (all checked in code/results before editing):
  - Headline system numbers come from the run with the out-of-domain check OFF (results/EA); now stated in S1 and S4.
  - The out-of-domain rule was chosen on SLURP dev + the 40 HR refusal texts + half of Svarah (3,472, small.en,
    results/J5/choice.json) and tested on the other half (3,142) + 17 held-out HR texts; now in S4, S5, Table 3, Fig. 2.
  - The validator checks answer type, intent and slot names only (aria/tier_b_local.py _validate_plan), not values.
  - The parser is the conference paper's (identical lexicon/schema hashes); "rebuilds every stage" removed.
  - The fallback is scored on SLURP only; Timers/STOP/Svarah/noise get recogniser + parser + routers.
  - The rules do not estimate P_B per score band; S3 now says they search the threshold on calibration outcomes.
  - Fine-tuning: lowest dev loss at step 600 (0.0804); early stopping ended at step 900; step-600 adapters kept.
  - No CLARIFY targets in training; clarify = 0 on all fine-tuned runs; no longer claimed as a working output.
  - Recogniser features described as in aria/asr_whisper.py (duration-weighted segment avg_logprob, lowest word
    log-prob, max no-speech over segments); parser intent = argmax summed trigger weight, ties by training prior.
  - "Best router setting" named (R3, system rule, per risk class) with its paired difference vs Tier B only
    (+0.04 points, CI -0.21 to 0.31, p 0.768, results/EA/comparisons.csv); 4-bit vs 16-bit stated as -1.00 points
    (CI -2.63 to 0.50); 54.67% at the conference rule is the fallback alone (J escalates 600/600, J4E4/summary.csv).
  - Cost notation unified (c_w, c_n; c_e for the parser-only rule); rationale for 5:1 given; sweep wording neutral.
  - The escalation cap was introduced after the sample results were seen; disclosed in S5.2.
  - STOP label for nested commands defined (outermost intent, nested words inside slot values: build_manifests.py).
- Licence finding: the STOP Dataset License Agreement (datasets/stop/extracted/LICENSE.txt, s6.1-6.2, 6.9) forbids
  derivative works and distributing the data or annotations. The public repo holds paper3/ and journal/
  domains/stop/{lexicon,schema,nested}.json (gazetteer of annotated slot values). sync_github.py now excludes them;
  removing them from GitHub (and from history) is waiting for Ashirbad's decision. Timers and Such is CC0, Svarah CC BY 4.0.
- References: 2 web-fetch workflows (each record re-checked by a second agent). Converted to published versions:
  QLoRA, Timers and Such, Shin et al., Geifman, FrugalGPT (TMLR 2024), RouteLLM (ICLR 2025, published title
  "...from Preference Data"), Hybrid LLM, token-level cascades, ToolEmu (ICLR 2024), AutoMix (NeurIPS 2024),
  Varshney, Geng (EMNLP), ESPnet-SLU, Li et al. (ICASSP), He and Garner (Interspeech); pages filled for Zadrozny
  and DolphinAttack. Added: Hazen et al. 2002, Bohus and Rudnicky 2005, Jitkrittum et al. 2023, Kamath et al. 2020,
  Larson et al. 2019, Diwan et al. 2021 (MUCS), Bisani and Ney 2004, Brier 1950, Fawcett 2006, Efron and Tibshirani
  1993, scikit-learn, PyTorch, Transformers, PEFT, spaCy, faster-whisper, CTranslate2, llama.cpp, Ollama,
  whisper-large-v3 model card, bitsandbytes. Not confirmed (left as they were): LoRA ICLR version, RED-ACE, Wornow
  PVLDB, Minkova, Prucha, VoiceAgentBench, Edu et al. issue/year.
- Builder: equations set with upright words/subscripts/tier labels; figure width capped at the text block; numeric
  table columns right-aligned; tables up to 20 rows kept on one page; line numbers in review builds; --final warns
  about pending references and empty sections; book and online (software) reference types.
- Figures: Fig. 1 adds the L4 -> L6 path (question or refusal), the out-of-domain check in L2, darker labels;
  Fig. 2 adds the Svarah halves and HR texts, the 120 refusals, a solid box for fallback answers.
- Checks after the fixes: 153 ledger rows, 0 unsourced; 0 shared 8-word runs; build 0 warnings; 29 pages;
  main text 8,053 words (over the plan's 6,100 for S1-S5: trim after S6). Copy:
  paper/ARIA_journal_draft_S1-S5_reviewed_2026-12-25.docx.
- New analysis scripts/ed_leakage_sensitivity.py -> results/ED/leakage_sensitivity.csv (reviewer 1 point 1; nothing
  refitted; paired cluster bootstrap 1,000, seed 42, reduced - all on the same resample):
  - SLURP whole test without the 74 train-text overlaps: Tier A 0.4035 -> 0.4012 (-0.0023 [-0.0057, -0.0002], p 0.022);
    Tier B only 0.58 -> 0.5789 (-0.0011 [-0.0034, 0.0005]); R3 system risk 0.5804 -> 0.5793; R3 cap 0.75
    0.5734 -> 0.5723 (-0.0012 [-0.0035, 0.0004]); oracle 0.6281 -> 0.627.
  - Without the 175 recordings whose text is among the fine-tuning inputs: Tier B only 0.58 -> 0.5768
    (-0.0032 [-0.0068, -0.0004], p 0.03).
  - SLURP router population (12,873; 73 removed): R2 AUC 0.7569 -> 0.7552; R3 (5 seeds) 0.8225 -> 0.8214
    (-0.0012 [-0.0028, -0.0001]).
  - STOP router test (999; 206 removed): Tier A 0.2492 -> 0.2194 (-0.0298 [-0.0617, 0.0004], p 0.056); R2 AUC
    0.7944 -> 0.8025, R3 0.8637 -> 0.8743 (both n.s.).
  - Timers test (240; 36 removed): Tier A 0.90 -> 0.8873 (-0.0127 [-0.0241, -0.0017]); R2 AUC 0.9041 -> 0.9116 (n.s.);
    R3 0.9372 -> 0.9293 (-0.0079 [-0.0199, -0.0008]).
- New scripts/ea_sbins_ci.py -> results/EA/s_bins_ci.csv: bootstrap CIs (1,000 utterance resamples, seed 42) for the
  router-score decile table; the rebuilt deciles match results/EA/s_bins.csv exactly (asserted). R3 top decile:
  Tier A 0.9013 vs Tier B 0.8982, A - B +0.0031 [-0.0210, 0.0287], p 0.88; decile 9: -0.0241 [-0.0602, 0.0088], p 0.15;
  deciles 1-8: Tier B ahead, every CI below 0. R2 top decile +0.0008 [-0.0286, 0.0256], p 0.996.
- New scripts/j_rq1_paired.py -> results/J3/rq1_paired.csv: parser on small.en vs large-v3 transcripts, all 13,078
  SLURP test recordings (runs/p3check and runs/lv3_full features), paired utterance bootstrap: intent 0.5989 -> 0.6404
  (+0.0415 [0.0358, 0.0475]); plan 0.3652 -> 0.4033 (+0.0381 [0.0322, 0.0439]); no parse +0.0009 (p 0.286); gap
  0.2337 -> 0.2371 (+0.0034 [-0.0012, 0.0084], p 0.146); far-field plan +0.0511 [0.0429, 0.0599], headset +0.0240
  [0.0180, 0.0301].
- Section 6 facts: workflow (8 gatherers + 8 verifiers) -> scratchpad s6facts.json; 1,299 facts, 17 verification
  failures, all display/format or population-wording issues (handled when writing the ledger rows).
- Figures 3 (decile chart from results/EA/s_bins_ci.csv) and 4 (accuracy against time from results/EA/curve.csv and
  summary.csv): paper/figures/fig3_deciles.py, fig4_accuracy_time.py; palettes checked with the dataviz validator
  (slots blue/orange and violet/aqua: CVD dE 26.6 and 27.0; contrast warnings handled by direct labels and markers).
- Section 6 drafted (RQ1-RQ5, nested commands, deployment, overlap sensitivity; Tables 5-11, Figs. 3-4). Ledger:
  677 rows, 0 unsourced; every S6 number has its own row where a verified fact or new result file holds it.
  Similarity: 0 shared 8-word runs. Approximate wording ("about four points", "about half") replaced by exact values.
  S5 statistics paragraph now describes the three added analyses. Main text (S1-S6) 10,901 words: over budget.
- 2026-12-25 (later, after the usage reset): Sections 7 (discussion), 8 (threats to validity), 9 (conclusion),
  declarations (10_declarations.md; funding, competing interests, CRediT and the AI-use statement left as notes for the
  authors) and Appendix A-B (11_appendix.md: fallback system prompt verbatim from data/ft/ft_meta.json, two training
  targets, released identifier files) drafted; abstract 247 words. Licence notes: Timers and Such CC0 1.0 (LICENSE file),
  Svarah CC BY 4.0 (hf/README.md); MUSAN and RIRS_NOISES carry no clear licence statement in their folders, so the
  data statement names only OpenSLR 17/28. The code-availability statement is not yet true while the STOP-derived files
  are on GitHub (review note added). Checks: 678 ledger rows, 0 unsourced; 0 shared 8-word runs; main text 12,913 words.
- Section 6 review (3 reviewers + 3 checkers, run wf_07254e3b-ce8 resumed after the usage reset): 92 findings, nearly all
  confirmed. Fixed: "most wrong plans come from slot filling" (false: wrong intents and no-parse are the larger share;
  now only says the gap does not narrow); write-class rate 21.87% is the per-risk-class R3 system row (labelled);
  "806 failures" removed; decile-9 CI orientation; non-significant 35.50 -> 32.33 now with CI/p (-3.17 [-7.56, 1.00],
  p 0.144); 30/125 vs 30/109 (fallback-only change) both given; signed differences throughout; RQ3 lead and Table 8
  put the whole-test result first; terms unified (wrong action, write-class wrong-action rate); Svarah OOD shares
  labelled small.en; 0.005 limit given as 0.50 points; memory unit GiB everywhere; S1 Svarah claims narrowed to
  recognition and confidence; S5 now defines the error classes, the transcript-level WER share, the Svarah AUC, the
  sign convention, the interaction, the pooled Timers CV, and the timing/memory/demo sources; S4 defines structure
  recovery and the mock handler; precise cross-references.
- New scripts/ea_all_pairs.py -> results/EA/comparisons_all.csv: paired difference vs Tier B only for every
  whole-test operating point and R3 vs R2 at every cap (same bootstrap; the 21 rows shared with
  results/EA/comparisons.csv reproduce it exactly). R3 - R2: cap 10% +0.0035 [-0.0007, 0.0087] p 0.106; 25% +0.0183;
  50% +0.0184; 75% +0.0135 (all p < 0.002). Oracle - Tier B +0.0480 [0.0409, 0.0552].
- Builder: tables longer than 12 rows break across pages with a repeated header; "< 0.002" kept on one line.
- Checks: 762 ledger rows, 0 unsourced; 0 shared 8-word runs; build 0 warnings. Prose 13,973 words (over the plan):
  trimming workflow running.
