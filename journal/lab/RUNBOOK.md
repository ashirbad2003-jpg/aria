# Lab day runbook: 6 October, from 3 pm (Sharda lab), no-pendrive route

Goal: only the GPU work (JOURNAL.md: J1 fine-tune Tier B, J2 REFUSE, J3/J4 large-v3 ASR). Everything is resumable:
if time runs out, pack what exists and continue at the next session. Speeds below are guesses until the benchmark
measures this PC.

All commands run in **PowerShell** in `C:\aria_lab\aria_journal` (use another drive if C: is short of space:
~45 GB needed). `$py` is short for `.\.venv_lab\Scripts\python.exe`.

## 0. Before you leave home
Send yourself `D:\voice rag\aria_lab_kit_small.zip` (6.5 MB: code + data + checksums), by email, WhatsApp/Telegram
to yourself, or Google Drive/OneDrive. Nothing else is needed: models and audio download at the lab.

## 1. Unpack (2 min)
Download the zip on the lab PC, extract it to `C:\aria_lab` (you get `C:\aria_lab\aria_journal`), then:
```
cd C:\aria_lab\aria_journal
```

## 2. Python with GPU support (~10-20 min, needs internet)
```
powershell -ExecutionPolicy Bypass -File lab\setup_lab.ps1
$py = ".\.venv_lab\Scripts\python.exe"
```
The last line must show `cuda True` and the GPU name. If not: stop and message Claude the output.

## 3. Downloads: start both right away, in two extra PowerShell windows (same folder, set `$py` again)
Models (picks the 7B if the GPU has >= 20 GB, else the 3B; plus Whisper large-v3; up to ~17 GB; checks every file
against the checksums verified on 5 Oct; must end with `ALL MODEL FILES VERIFIED`):
```
& $py lab\get_models.py --models-dir C:\aria_lab\models
```
SLURP audio (3.65 GB from Zenodo, md5-checked and extracted; only the Whisper job needs it, so let it run in the
background):
```
& $py lab\get_slurp_audio.py --datasets-dir C:\aria_lab\datasets
```
Either one stops? Run the same command again: it resumes.

## 4. Fine-tune benchmark, then fine-tune (as soon as the models are verified)
```
& $py scripts\lab_bench.py --models-dir C:\aria_lab\models --skip-asr
```
It prints the minutes per epoch and the exact fine-tune command (7B or 3B, batch size). Run it with
`--max-minutes` = the time you have left minus ~75 min (inference + ASR + packing), e.g.:
```
& $py scripts\ft_train.py --model C:\aria_lab\models\Qwen2.5-7B-Instruct --name qwen2.5-7b-ft --batch 16 --grad-accum 2 --max-minutes 90
```

## 5. Fine-tuned Tier B on the evaluation sets (~20-40 min)
```
& $py scripts\ft_infer.py --base C:\aria_lab\models\Qwen2.5-7B-Instruct --adapter models_ft\qwen2.5-7b-ft\adapter --tag qwen2.5-7b-ft
```
It prints the dev exact-plan rate and how many of the 17 held-out HR commands it refuses (Paper 3's prompt-only 7B
got 19.2% exact plans on test). With the 3B: use its model path and the tag `qwen2.5-3b-ft` in steps 4 and 5.

## 6. Whisper large-v3, with the time that is left (needs the audio from step 3)
Quick speed check, then the run (order: test -> calib -> dev -> train -> rest; stop any time with Ctrl+C):
```
& $py scripts\run_asr_gpu.py --model C:\aria_lab\models\faster-whisper-large-v3 --workers 2 --limit 60 --audio-to C:\aria_lab\datasets
& $py scripts\run_asr_gpu.py --model C:\aria_lab\models\faster-whisper-large-v3 --workers 2 --audio-to C:\aria_lab\datasets
```
(If 1 worker was faster in the check, use `--workers 1`.) Two GPU PCs: run step 6 on the second PC in parallel.

## 7. Last 15 minutes: pack and send home
```
& $py lab\pack_results.py
```
It makes `C:\aria_lab\aria_lab_return_<date-time>.zip` (fine-tuned adapter + newest checkpoint + new caches + logs;
a few hundred MB). Upload it to Google Drive/OneDrive (or WhatsApp to yourself), and tell Claude at home.
Then delete `C:\aria_lab\datasets` and `C:\aria_lab\models` from the lab PC (SLURP audio is CC BY-NC: no
redistribution; the PC is shared).

## If something goes wrong
- Out of GPU memory in step 4: add `--batch 8 --grad-accum 4` (or `--batch 4 --grad-accum 8`), same command again;
  it resumes from the last checkpoint.
- ASR error mentioning cudnn/cublas DLLs: Whisper on GPU is not set up; do steps 4-5 only and message Claude.
- pip or Hugging Face blocked by the lab network: message Claude (phone, Remote Control) with the error.
- Anything else stops: run the same command again; finished work is kept.

(With a pendrive instead: `lab\copy_to_usb.ps1` on the laptop, copy to the lab PC, skip step 3, run
`lab\verify_models.py --models-dir C:\aria_lab\models --offline`, use `lab\copy_back.ps1` in step 7.)
