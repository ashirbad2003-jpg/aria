# ARIA journal configuration ("J"): brief and plan

Created 2026-10-05. Owner: Ashirbad Sai. This folder is the **journal version** (decision 22): the full architecture
scaled up with university GPU resources. The conference version lives in `D:\voice rag\aria_p3` and is **frozen**
(Paper 3 numbers + the stage demo). Nothing here may write into `aria_p3`.

## Rules (inherited from the Paper 3 brief; they still override everything)
1. Never invent, round up or estimate a result. A number is reported only if a script here produced it.
2. Fix every seed (42 unless stated) and log it.
3. Everything resumes: long jobs cache one line per item and skip items already done.
4. Log as you go in `results/RUN_LOG.md`, including every deviation and the reason.
5. **Same splits as Paper 3** (`data/manifests/*.jsonl`): train for fitting, dev for tuning, calibration for isotonic
   and tau, **test scored once per configuration**. Nothing is fitted or tuned on test.
6. The architecture stays the same (L1-L6); the changes below are the approved journal upgrades. Anything else:
   ask Ashirbad first.

## Approved upgrades (Ashirbad, 5 Oct: "all if possible")
| ID | Layer | Change from Paper 3 | Where it runs |
|---|---|---|---|
| J1 | L4 Tier B | Fine-tune the LLM (QLoRA) on SLURP train: transcript -> plan JSON. Inputs: gold text and the small.en ASR transcripts of the training clips. 7B if the GPU has >= 20 GB, else 3B | lab GPU |
| J2 | L4 Tier B | Teach REFUSE for out-of-domain requests: 57 of Paper 2's 64 HR commands (the 7 that are SLURP-style, e.g. "book me a flight", "play some music", "what is the weather", plus 2 ambiguous scheduling commands, are excluded); 40 train / 17 held out (seed 42) to measure generalisation | lab GPU (with J1) |
| J3 | L1 | Whisper large-v3 (turbo as the fallback) instead of small.en; same settings otherwise (beam 5, word timestamps, no VAD) | lab GPU |
| J4 | data | ASR on all SLURP training clips (40,493), not just the 12,074 used in Paper 3 | lab GPU, as time allows |
| J5 | L2 | Tier A out-of-domain check: NO_PARSE when only function words match (found with the live demo) | laptop |
| J6 | data | New corpora (e.g. Fluent Speech Commands, Speech-MASSIVE) **after** licence and size checks; each is a new domain | later, not on 6 Oct |

## The lab day (6 Oct, from 3 pm, ~3-5 h): GPU work only, in priority order
1. `lab/setup_lab.ps1` (venv + CUDA torch + packages) and `scripts/lab_bench.py` (GPU, VRAM, ASR and fine-tune speed).
2. **J1+J2:** `scripts/ft_train.py` -> LoRA adapter in `models_ft/`. Then `scripts/ft_infer.py` on the existing small.en
   transcripts: dev (all), the 600-clip calibration sample, the 600-clip test sample, the 17 held-out HR commands.
3. **J3/J4:** `scripts/run_asr_gpu.py` over SLURP in the order test -> calib -> dev -> train (Paper 3 subset) -> rest of train.
Two GPU PCs: run 2 and 3 side by side. Bring back: `cache/`, `models_ft/` (adapter), `results/`, `lab/*.log`.

## After the lab (laptop, CPU)
E4/E4b with the fine-tuned Tier B (same 600 + 600 samples, so the comparison with Paper 3 is paired); Tier A, features and
routers R0-R3 rebuilt on the large-v3 transcripts; E1/E2/E5 re-run; J5; then J6 when ready.

Models (downloaded 5 Oct to `D:\voice rag\models`, outside both projects): Qwen2.5-7B-Instruct (Apache-2.0),
Qwen2.5-3B-Instruct (Qwen research licence: non-commercial research), Qwen2.5-0.5B-Instruct (Apache-2.0, CPU tests only),
faster-whisper large-v3 and large-v3-turbo (MIT).
