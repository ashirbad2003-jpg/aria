# ARIA Paper 3: NEXT_STEPS (handover file; keep updated after every step)

Last updated: **2026-10-05**. Project: `D:\voice rag\aria_p3` (brief = `CLAUDE.md`). The Paper 2
copy is `D:\voice rag\aria_impl` (never touch it). Raw data: `D:\voice rag\datasets\`. Python:
`.venv\Scripts\python.exe` (3.11.9). Detailed history: `results/RUN_LOG.md`. Paper-facing numbers:
`results/RESULTS_FOR_PAPER.md`.

**Before any timing:** laptop on AC, Windows power mode "Best performance", fan profile "Performance"
(MyASUS; Ashirbad sets these himself). Check with
`.venv\Scripts\python.exe -c "from scripts.power_state import power_state; print(power_state())"`.
cpu_perf_pct should be > 100 under load; 67% meant thermal throttling before the fan fix.
Never run the LLM and Whisper at the same time: on this CPU the LLM slows to ~4 min per call.
Check free RAM before starting heavy jobs. Out-of-memory once made 7 ASR clips fail.

---

## 1. Running right now

**Journal version (decision 22/24, 5 Oct):** separate workspace `D:oice ragria_journal` (brief `JOURNAL.md`, lab runbook `lab/RUNBOOK.md`, log `results/RUN_LOG.md`). This aria_p3 folder stays frozen (Paper 3 + stage demo).

Nothing (the demo server runs only while `run_demo.bat` is open).

**Live demo, quick version: DONE 2026-10-02** (`run_demo.bat` -> http://127.0.0.1:8765; `aria/pipeline_p3.py`,
`app/server.py`, `app/static/index.html`). Possible next steps, if Ashirbad wants them:
L5 execution against a mock backend (~10 intents) + L6 verifier (vacuous-operation check), a CLARIFY reply turn,
a STOP nested-command example (C3 dependency order). Paper writing and the journal configuration are separate.

---

## 2. Done (numbers in RESULTS_FOR_PAPER.md / RUN_LOG.md)

- **Phase 0:** env (`results/env.json`); Paper 2 reproduced (F1, exec, AUCs, weights exact; latency 3.77/5.71 ms on AC).
- **Phase 1:** `aria/asr_whisper.py` returns per-word `words`; speech gate; timing (`results/asr/timing_phase1.csv`).
- **Phase 2:** datasets + manifests (`data/manifests/*.jsonl`): SLURP, Timers (real), STOP (test audio +
  all text; archive deleted), Svarah (HF_HOME = `D:\voice rag\hf_home`), MUSAN noise, RIRS_NOISES.
- **Phase 3 ASR:** complete. 45,075 clips (`cache/asr/*.jsonl`: SLURP 31,265 + STOP 5,003 + Svarah 6,656 + Timers 2,151), small.en int8 beam 5, 3 workers x 4 threads,
  plan `data/manifests/asr_plan.json`. WER: SLURP test 20.88% (headset 14.35 / far 26.88), Timers test 8.11%,
  STOP 4.57%, Svarah 9.45% (`results/asr/wer.csv`).
- **Phase 4 Tier A:** SLURP (delta, k=100; dev ASR y_exec 0.3586, checkpoint passed), Timers (numeric slot
  grammar; dev ASR 0.8376, passed), STOP (delta, k=200; non-eval 80% ASR 0.2637, passed). D1 in
  `domains/<corpus>/lexicon.json, schema.json, risk.json`; STOP nested detector `domains/stop/nested.json`.
- **Phase 5 features:** `cache/features/<corpus>.parquet`, `cache/seq/<corpus>.npz`; 0 alignment failures.
  Cross-fitted train features `*_trainoof.*` (SLURP, Timers).
- **Phase 6 routers:** SLURP, Timers (brief + crossfit variants), STOP (brief). `results/E1/metrics.csv`,
  bundles `domains/<corpus>/router_*.json|pt`. R3 encoder padding bug fixed and everything re-run (15:25).
- **E1/E2** tables for all three corpora; **E3** (gold parses + ASR parses; `results/E3/order.csv`);
  **E5b** accent (`results/E5/accent_*.csv`, incl. B6 per-language table with speaker proxy + CIs);
  **E5c** transfer (`results/E5/transfer.csv`); **latency** for ASR/parse/route (`results/latency.csv`);
  Tier B latency test with prompt v1 (`results/tierb/latency_phase7.csv`; superseded by A3).
- Plan items done: **B5** (E3 framing), **B6** (per-language WER), **B7** (Limitations section).
  Ashirbad's full plan is recorded in RUN_LOG ("Ashirbad's answers and the plan from here").

---

## 3. Left (Ashirbad's plan A-D), in order

### A. Tier B (big run on a college lab PC)
- [x] **A1 DONE (20:20):** prompt v3 FROZEN (`PROMPT_VERSION["slurp"]="v3"`, `domains/slurp/tierb_prompt.json`);
      dev: 7B v3 15.0% correct plans, 3B v3 5.0% (table in RUN_LOG). Old notes on A1 follow:
      finish prompt dev: 7B v2, then **v3** for 3B and 7B:
      `... tierb.py devtune slurp --model <m> --version v3 --n 60`. v3 = stricter slot rules + 2 no-slot
      examples + per-intent anyOf schema. Code is ready but **untested with Ollama**: check that Ollama accepts
      the anyOf schema. Pick the final version from dev (correct-plan rate first), **freeze it** (set
      `PROMPT_VERSION["slurp"]` in `scripts/tierb.py`; save the prompt text + schema to
      `domains/slurp/tierb_prompt.json`), log v3 scores and 3B vs 7B on dev. Max 3 versions: no v4.
- [x] **A3 DONE (22:25)**: 3B 4.81 s, 7B 6.92 s per call (`results/tierb/latency_dev_v3.csv`). Spec was: re-time 3B and 7B on this laptop with the frozen prompt, 20 DEV calls each, only when the machine
      is quiet (E5a done). This is the latency the paper reports. Needs a `--split dev` option in
      `cmd_latency` (it currently samples test clips).
- [x] **A4 DONE (20:35)**: `lab_kit/` built with `scripts/build_lab_kit.py`; `--check` passed on the laptop. Real-call smoke test (2 clips x 6 jobs) PASSED 22:40; import dry-run passed. Original spec: Tier B code, frozen prompt + schema, text-only inputs (ids, ASR transcripts,
      gold) for the 600-clip stratified test sample (`tierb.py sample slurp --router R2 --n 600`, seed 42;
      the first 200 ids are for the ablations) and the 2 ablations (noclarify, unconstrained); `run_lab.py`
      (check Ollama + print digests; `env_lab.json` with CPU/GPU/RAM/OS; all jobs x both models, temperature 0,
      resumable, same cache format as `cache/tierb/`); `README_LAB.txt` (Windows; standalone Ollama zip,
      no admin; copy models from USB; digests). Model files live in `C:\Users\ASHIRBAD SAI\.ollama\models`
      (manifests + blobs; 3B id 357c53fb659c, 7B id 845dbda0ea48).
- [x] **A5 DONE**: `scripts/import_lab_results.py` (tested on the smoke kit; `--kit` option). Spec: verify digests + no missing ids, then merge into `cache/tierb/`.
- [x] (22:45) Tell Ashirbad the lab kit is ready (after the A3 smoke test): copy `lab_kit/` to USB, follow README_LAB.txt; results go back into `lab_kit/out_returned/`, then `python scripts\import_lab_results.py`.

### B. Fixes before numbers are final
- [x] **B1 DONE (21:26)** Cluster bootstrap by utterance. NOTE: train_router already resampled SLURP by slurp_id and STOP by
      utterance from the start; only Timers resampled clips. New `scripts/router_stats.py` computes all CIs and
      p-values from saved predictions for unit = utterance (Timers: identical normalised sentence) AND clip
      (old-vs-new log) -> `results/E1/stats.csv`.
- [x] **B2 DONE (21:26)** R3nolp (no log-p channel; 1,084 params, asserted) is added to `train_router.py`.
- [x] **B3 DONE (21:26)** R3 as mean +- std over 5 seeds; `router_stats.py` averages seeds inside each resample.
      -> Done: re-run `train_router.py` for slurp, slurp --crossfit, timers, timers --crossfit, stop
      (now also saves `cache/router_preds/*.parquet`), then `router_stats.py`, then update RESULTS
      (replace any single-seed R3 CI, e.g. "seed 42: ...", with the seed-averaged CI).
- [x] **B4 DONE (21:26)** `scripts/timers_cv.py` (written, not run): 5-fold speaker-disjoint CV over all 2,151 Timers clips,
      Tier A re-induced per fold, isotonic inside fold -> `results/E1/timers_cv*.csv`.

### C. After E5a (no Tier B)
- [x] **C1 DONE**: `results/E5/snr.csv` (R3 = 5-seed mean via `scripts/save_r3_seeds.py`).
- [x] **C2** E5c transfer done (R1/R2 only; R3 dropped because its bundle is single-seed).
- [x] **C3** table in RESULTS_FOR_PAPER ("C3: cost-weighted loss ... risk-tiered vs global tau").
- [x] **C4 DONE** Figures: `scripts/make_figures_p3.py {e5b|e1|e5a}` (palette validated with the dataviz
      validator; direct labels + line styles because 3 slots are < 3:1 contrast). **e5b DONE**
      (`results/figures/E5b_feature_distributions.png/.csv`). **e1 DONE** (`E1_roc_reliability_{slurp,timers,stop}.png/.csv`). **e5a DONE**. C4 complete.

### D. Tier B test run ON THIS LAPTOP (decision 22), then E4  <- NEXT
Run (resumable; ~3.3 h total; nothing else heavy running, never with Whisper), one command at a time:
`.venv\Scripts\python.exe scripts	ierb.py run slurp --model <qwen2.5:3b-instruct|qwen2.5:7b-instruct> --condition <main|noclarify|unconstrained>`
(writes `cache/tierb/slurp_<model>[_<condition>].jsonl`, the same files e4_replay.py reads; skip step 1 below.)
Original lab-kit route kept below for reference.
Everything is built and tested (RUN_LOG 2026-09-27). When the `out` folder is back in `lab_kit/out_returned/`:
1. `.venv\Scripts\python.exe scripts\import_lab_results.py --dry-run`, then again without `--dry-run`.
2. `.venv\Scripts\python.exe scripts\e4_replay.py all` -> `results/tierb/test_scores.csv`, `test_per_clip.csv`,
   `results/E4/{cost_curve,cost_grid_risk,summary,comparisons}.csv`, `replay_config.json`, `results/traces.json`
   (refuses to write if any Tier B answer is missing).
3. `.venv\Scripts\python.exe scripts\make_figures_p3.py e4` -> `results/figures/E4_cost_curve.png/.csv`.
4. Add to RESULTS_FOR_PAPER: Tier B test table, E4 tables (operating points at c_sf = 5; comparisons),
   CLARIFY and schema ablations, traces summary; note 14/600 clips with repeated slot types (Tier B dict
   plans cannot express them); remove "pending" notes. Then RUN_LOG, then zip `results/` + `domains/` as
   `aria_p3_results.zip`.
Fallback, only if Ashirbad asks: run the 2,000 calls on this laptop with `scripts/tierb.py run slurp --model <m>
--condition <c>` (A3 means: 3B ~80 min + 7B ~115 min + loads, about 3.3 h, which is over the 3-hour rule, so ask first).

- [x] **E4 DONE (29 Sep, laptop run; lab import not needed)**; spec was: Import lab results; **E4** (cost curve over tau, global vs risk tau, with/without CLARIFY, 3B vs 7B,
      system y_exec, escalation, latency from the laptop timing) -> `results/E4/`.
- [x] `results/traces.json` (6 clips) DONE.
- [x] DONE 29 Sep: Final RESULTS_FOR_PAPER.md; zip `results/` + `domains/` -> `aria_p3_results.zip`.

---

## 4. Decisions made so far (who, when)

1. Paper 2 copy = `aria_impl` (the brief's path `aira` does not exist). Not touched.
2. Downloads <= 25 GB without asking (Ashirbad, 25 Sep). MUSAN: noise folder only, archive deleted.
3. SLURP calibration = 20% of train sentences by slurp_id (seen-speaker). Timers calibration = 20% of train
   speakers (Ashirbad approved).
4. SLURP gold intent = scenario_action (60). One ambiguous clip (audio-1502309360-headset) dropped.
5. ASR: small.en int8 beam 5, 3 workers x 4 threads, one frozen cache. The 3-hour limit is lifted for the ASR
   pass only.
6. ASR sample plan: SLURP dev 2,041, test all, train 12,074, calib 4,072 (by sentence, stratified by
   scenario); Timers all; STOP test 5,003 (by utterance); Svarah all.
7. STOP licence accepted by Ashirbad. Test audio + text kept; `test_0` path typo fixed; global manifest used;
   no speaker ids; gender/native not copied.
8. STOP router split = 60/20/20 by utterance within the transcribed test clips (Ashirbad approved). STOP nested
   detector for E3 (approved).
9. Tier A: trigger statistic (delta vs z) tuned with k on dev. Timers: numeric slot grammar + induced
   defaults. Normaliser handles numbers/times/fractions.
10. Routers: main = brief design; crossfit variant as a robustness check (agrees within 0.003 AUC).
11. R3 padding bug fixed (conv outputs masked); lexicon tie-order made deterministic.
12. E3 detector: dev-chosen k=100, theta=5 is final (not the grid-edge run).
13. Svarah speaker proxy = distinct demographic profile (115 vs 117 on the card).
14. Tier B: prompt revised on dev only (max 3 versions); both models run; big run on the lab PC; laptop timing
    is the reported latency (Ashirbad, 26 Sep).
15. E5a paused while prompt dev ran (the LLM is starved when Whisper runs); resumed 20:20.
16. Tier B prompt v3 frozen (chosen on dev by correct-plan rate); both models go to the lab.
17. Tier B test sample = 600 clips stratified by R2 raw-score deciles (seed 42); ablations = first 200 ids.
18. E1/E2 tables in RESULTS are GENERATED by `scripts/results_tables.py` (never hand-copied); re-run it after any router change.
19. Svarah speaker proxy for B6; Timers utterance = identical normalised sentence for B1.
20. Reported Tier B latency = laptop A3 numbers (3B 4.81 s, 7B 6.92 s); the v1 test timing is superseded.
21. E4: global tau swept as a curve; risk tau as a (read, write) grid and compared at the calibration-chosen
    thresholds. Traces: R2 + 7B at the risk tau (c_sf = 5), rule-based seeded selection fixed before any Tier B
    test answer was seen.
22. (29 Sep, Ashirbad + guide) Paper 3 = conference paper from the laptop "mini" configuration; a journal
    version later uses university GPUs for a fine-tuned full architecture (separate work). Tier B test run on the
    laptop, since the lab date is 6 Oct; frozen prompt/schema hashes verified identical first.
23. (29 Sep, Ashirbad) E4: report the negative result (option 1) AND add a system-level tau chosen on a 600-clip
    calibration sample with Tier B answers (option 2); rule fixed in RUN_LOG before the calibration answers existed.
