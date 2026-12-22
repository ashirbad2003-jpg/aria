# ARIA · confidence-aware routing for voice-driven automation

> **Speech systems can understand you and still do the wrong thing.** ARIA decides, command by command, whether a fast rule-based executor can be trusted or whether the command should go to a local LLM, using the speech recogniser's own confidence as evidence.

**Status:** design paper accepted for oral presentation at IEEE AUTOCOM-2026 · real-speech study accepted for oral presentation at ICACDS 2026 (Springer CCIS) · journal version in progress
**Code:** in this repo, see [What's in this repo](#whats-in-this-repo). Contact: **ashirbadsai39@gmail.com** · [portfolio](https://ashirbad2003-jpg.github.io)

---

## The problem: right intent, wrong action

A voice command only counts if the intent **and** every detail in it (the name, the number, the time) come out right. Measured that way, a rule-based parser loses a lot between "understood" and "done":

<p align="center"><img src="assets/intent_vs_execution.png" width="560" alt="Intent accuracy vs exact execution on SLURP, STOP and Timers and Such"></p>

The first paper found the same thing on simulated noisy speech: intent F1 stayed at **0.923** while only **47.8%** of commands executed correctly.

## The design

Two tiers and a router between them. Tier A is a rule-based parser that runs in milliseconds. Tier B is a local LLM (Qwen2.5 3B / 7B through Ollama) that returns a plan, asks to clarify, or refuses. The router scores each command from per-word recogniser confidence, timing and simple parse features, and it is trained on one label: **did the command execute exactly right?**

<p align="center"><img src="assets/architecture.png" alt="ARIA architecture: capture, recognition, parse and features, routing, interpretation, execution, verify and reply"></p>

How the router "listens": per-word confidence on three real SLURP test clips, and what it did with each.

<p align="center"><img src="assets/word_confidence.png" width="640" alt="Per-word recogniser confidence for three SLURP clips and the routing decision for each"></p>

## What the real-speech study found

Four public corpora: **SLURP, STOP, Timers and Such, Svarah** (Indian-accented English). Whisper small.en on a laptop CPU, no GPU.

- **Train on outcomes, not intents.** The same router trained on execution labels beats the intent-trained one on all three task corpora: AUC 0.7313 → 0.7554 (SLURP), 0.6387 → 0.7356 (STOP), 0.8195 → 0.9716 (Timers and Such). The intent-trained router is badly overconfident: calibration error on SLURP is 0.2029 against 0.0267.
- **A 1,132-parameter CNN over words** lifted the router's AUC on SLURP from 0.7645 to 0.8185 (mean of five seeds).
- **Acoustics matter more in noise.** Acoustic features add +0.013 AUC on clean speech and +0.043 with noise at 5 dB, without retraining the router or its thresholds.

<p align="center"><img src="assets/noise_robustness.png" width="640" alt="WER and router AUC under noise and reverberation"></p>

- **The result that didn't go my way:** a local LLM fallback lowered correct executions. On 600 SLURP test clips the rule parser alone executed 35.3% correctly; sending everything to the 7B model gave 19.2%. The tiers are complementary, though: picking the right one per command would reach 43.3%.

<p align="center"><img src="assets/llm_fallback.png" width="640" alt="Tier B outcomes on 600 SLURP clips and which tier is right"></p>

- **People speak in the wrong order.** 99.19% of nested multi-intent commands in STOP's test set are spoken in an order that breaks their dependency.
- **Accents:** Indian-accented English from Svarah transcribed at 9.45% word error rate on the same laptop setup.

## Built with

Python · faster-whisper · spaCy · scikit-learn · PyTorch · Ollama (Qwen2.5 3B / 7B) · structured JSON decoding

## What's in this repo

| Folder | What it is |
|---|---|
| [`paper3/`](paper3) | Code, results and router bundles of the real-speech study (ICACDS 2026). It also holds the design-paper prototype with the simulated recogniser (`aria/asr_sim.py`, `demos/`, `tests/evaluate.py`). Experiment outputs are in `results/`, with the summary in `results/RESULTS_FOR_PAPER.md` and the full log in `results/RUN_LOG.md`. |
| [`journal/`](journal) | The journal configuration, still in progress: Whisper large-v3, the parser and routers rebuilt on the full training set, a fine-tuned Qwen2.5-7B fallback, the full-system evaluation and the live demo (`app/`). Scripts are in `scripts/`, cloud and GPU run kits in `lab/`, outputs in `results/` with `results/RUN_LOG.md`. |
| [`assets/`](assets) | Figures used on this page. |

Both folders are copies of the working project folders. Left out: Python environments, model weights (Ollama models and the fine-tuned adapter), dataset manifests, ASR and feature caches, and all audio. `journal/scripts/sync_github.py` lists the exact rules.

To run the code you need the public corpora (SLURP, STOP, Timers and Such, Svarah, MUSAN) from their official sources, Python 3.11, and Ollama for the LLM tier. The demos are `run_demo.bat` in each folder. Paths in the scripts point to the author's machine (`D:\voice rag\...`) and need changing.

## Data and licences

No audio is in this repo. Files derived from the corpora (lexicons, transcripts in per-clip result tables, sample ids) follow the licence of the corpus they come from. SLURP is CC BY-NC, so none of it may be used commercially. Check each corpus's official page before reusing anything.

## Publications

1. A. Sai, A. K. Agrawal. *Confidence-Aware Cascade Routing for Voice-Driven Robotic Process Automation.* 4th International Conference on Automation and Computation (AUTOCOM-2026), Graphic Era Hill University, Dehradun. Accepted, oral. To appear in IEEE Xplore (Paper ID 1469).
2. A. Sai, A. K. Agrawal. *Execution-Grounded Cascade Routing for Voice-Driven Robotic Process Automation: An Evaluation on Real Speech.* 10th International Conference on Advances in Computing and Data Sciences (ICACDS 2026), Springer CCIS. Accepted, oral. Camera-ready submitted (Paper ID 164).

---

M.Tech research at Sharda University, guided by Dr. Amrit Kumar Agrawal.
