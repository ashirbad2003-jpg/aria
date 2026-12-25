# ARIA journal: NEXT_STEPS (handover; keep updated)

Last updated: **2026-12-20**. Brief: `JOURNAL.md`. Log: `results/RUN_LOG.md`.
**GPU work now runs in the cloud: `lab/RUNBOOK_CLOUD.md`** (Kaggle for Whisper large-v3, RunPod for the Tier B
fine-tune). The DGX lab plan below (`lab/RUNBOOK.md`) is kept for reference only: the 6 Oct lab day never ran.
The conference configuration `D:\voice rag\aria_p3` (Paper 3 + stage demo) is frozen; never write there.

## Now (2 Dec, evening): all GPU work for J1-J4 is done; the rest runs on the laptop
Nothing is running. The RunPod pod should be terminated: Ashirbad to confirm it is gone from the Pods list.
- **J1 + J2 (RunPod A40, 1 Dec):** fine-tuned Qwen2.5-7B adapter in `models_ft/qwen2.5-7b-ft/adapter`.
  - Early stopping at step 900; best dev loss 0.0804.
  - Fine-tuned Tier B answers on the 600 calib + 600 test samples in `cache/tierb/*qwen2.5-7b-ft*`.
  - dev exact plan 0.5999 (mixed gold + small.en text); held-out HR REFUSE 16/17.
- **J3 + J4 (Kaggle 2 x T4, 1-2 Dec):** `cache/asr_large-v3/slurp.jsonl` has all 72,394 SLURP clips, checked:
  0 duplicates, 0 missing.
- **Next, laptop only:**
  1. Score the test sample, paired against Paper 3's prompt-only Tier B. `e4_replay.py` / `e4_system_tau.py` need
     the LLM list as a parameter.
  2. The large-v3 pipeline: Tier A outcomes and features on `cache/asr_large-v3`, then routers R0-R3, then
     E1/E2/E5.
  3. WER of large-v3 vs small.en.
  4. J5.
- **Still needs a GPU (short):** the fine-tuned Tier B on the large-v3 transcripts of the calib and test samples
  (`ft_infer.py --asr large-v3 --sets calib test`). Inference took about 0.15 s/item on the A40.
- Kaggle GPU time this week: the four logged run times sum to 45,751.8 s = 12.7 h of the 30 h/week.

## 2026-12-09 evening (resumed)
- DONE, job 1: paired test lv3_full vs lv3_sub (scripts/j3_paired.py -> results/J3/paired_full_vs_sub.csv).
  - R3 AUC 0.8173 -> 0.8225, +0.0052 [0.0021, 0.0087], p < 0.001.
  - R1 and R2 +0.002 (p 0.028 / 0.018); R0 not significant.
  - Silent failures at the risk tau rose, because the new taus escalate less (see RUN_LOG).
- DONE 2026-12-10, job 2: Kaggle V2 finished, output in cache_kaggle/tierb/, scored by scripts/j4_tierb_lv3.py ->
  results/J4/tierb_lv3.csv. Same-hardware (T4) large-v3 vs small.en Tier B correct-plan rate: test 0.5467 vs 0.4850
  (+0.0617, CI [0.0329, 0.0893]); calib 0.5367 vs 0.4817 (+0.0550). A40-vs-T4 control: 96.2% / 97.0% identical answers;
  test +0.0083 (p 0.01), calib +0.0017 (p 0.866). NEXT: E4 with the T4 large-v3 answers (steps 4 below).
- (history) job 2: Kaggle notebook ashirbad2003/aria-tierb-lv3, version 2 (GPU T4 x2), input = private dataset
  (version 1 failed at the smoke test: Kaggle's torchao 0.10.0 vs peft 0.21.2; the cell now uninstalls torchao.
  The base-model SHA-256 check passed in V1. See RUN_LOG 2026-12-10.)
  ashirbad2003/aria-tierb-kit (= D:/voice rag/aria_tierb_kit.zip). Driver lab/kaggle_tierb.py.
  - Output: cache_kaggle/tierb/*.jsonl + tierb_kaggle_summary.json.
  - When it is finished:
    1. Download the output into aria_journal/cache_kaggle/ (keep it separate from cache/).
    2. Check the summary (4 runs x 600, exit 0).
    3. Run scripts/j4_tierb_lv3.py, which writes results/J4/tierb_lv3.csv: an A40-vs-T4 control first, then
       large-v3 vs small.en.
    4. Then E4 with the T4 large-v3 answers (e4_replay.py / e4_system_tau.py need the LLM list as a parameter).
- DONE 2026-12-10, E4 full system: scripts/j4_e4_system.py -> results/J4E4/ (reproduces Paper 3 E4 96/96).
  J (large-v3 + lv3_full routers + ft 7B) y_exec 0.5450 (R2) / 0.5437 (R3) vs Paper 3 0.3033 / 0.3063 on the same
  600 test clips at the per-risk-class tau. HEADLINE INSTEAD Paper 3's chosen config (R2, global tau): 0.5467 vs 0.3550. The router escalates 91-100% and the routed system equals Tier B alone (oracle 0.5967).
  Oracle-gap analysis (scripts/j4_e4_gap.py, RUN_LOG 2026-12-10): the router is the oracle approximator (a perfect
  one gives 0.5967), but in every s decile Tier B is right at least as often as Tier A, so no tau helps accuracy;
  the router's value with the ft Tier B is fewer LLM calls (needs CPU timings: demo step 3). Tier B's slot dict
  cannot hold repeated slot names (0/14 test clips); fixing it = new fine-tune, ask Ashirbad.
- DONE 2026-12-10, demo step 3 (CPU timings) + latency-aware E4 (RUN_LOG 2026-12-10, last entry):
  fine-tuned 7B merged and quantised on Kaggle (aria-gguf), Ollama tag aria-ft-7b (D:/voice rag/models/qwen2.5-7b-ft-gguf).
  Laptop: large-v3 8.9323 s/clip, Q4 Tier B 3.6326 s/call (results/latency_journal.csv); Q4 vs T4 correct-plan
  -0.0100, p 0.296. Latency curve: results/J4E4/latency_*.csv. R3 esc_cap 0.75: 0.5283 at 11.448 s vs Tier B only
  0.5367 at 12.567 s. Option not run: large-v3-turbo (ASR is now the largest stage); it would need new features
  and routers, so ask Ashirbad.
- DONE 2026-12-11, J5 (RUN_LOG 2026-12-10 and 2026-12-11; results/J5/). Tier A switch: TierA.load(dir,
  ood_check=True), off by default. NEXT: the journal demo, with the switch on.
- DONE 2026-12-11, results page: results/figures/journal_report.html (scripts/j_report.py + j_report_template.html).
  Ashirbad wanted to see the charts before the demo is built.
- 2026-12-20, JOURNAL PAPER started: paper/JOURNAL_PLAN.md (draft 1). Decisions D2-D5 accepted as recommended,
  D1 (target journal) deferred. Ashirbad: finish all experiments, code and deployment first, writing after.
- DONE 2026-12-20 (RUN_LOG 2026-12-20, three entries):
  - E-A on Kaggle (whole test 13,070 + calib 10,125 answers): results/EA (check off), results/EA_j5 (the deployed
    J5 check on, taus the demo reads), results/EA_j5/j5_on_vs_off.csv.
  - E-B 2x2 on the laptop: results/EB.
  - E-C on Kaggle (large-v3 on Timers, STOP, Svarah, 5 noise conditions):
    - runs/lv3_ec (Paper 3's analysis steps, plus the Timers crossfit check).
    - results/EC/compare_*.csv (small.en vs large-v3) and results/EC/wer_paired.csv.
  - E-D: results/ED (Tier B errors incl. the whole test set, leakage audit, memory). The sample vs whole check, the
    cost sweep and wrong write-class actions are in results/EA.
  - Oracle-row reporting bug fixed in j4_e4_system / eb_factorial / ea_full_system; only oracle rows changed.
  - Deployment: the journal demo is tested end to end on the laptop. scripts/demo_check.py ran 24 clips, with
    results/deploy/demo_check.{csv,json}. The microphone endpoint and the browser page also pass.
- NEXT:
  1. DONE 20 Dec: demo approved by Ashirbad (voice-only, journal-only, idle view shows L1-L4 with laptop times).
  2. Update the visual results page (scripts/j_report.py) with the whole-test, E-C and J5 numbers.
  3. 21 Dec: start writing, beginning with section 1 (Introduction), from paper/JOURNAL_PLAN.md. Numbers come from the
     CSVs above, logged in paper/NUMBERS.csv.
- 2026-12-22: Section 1 (Introduction) + Table 1 drafted -> paper/ARIA_journal_draft_S1_2026-12-22.docx, sent to Ashirbad for review. Tooling and checks in paper/README.md. NEXT: his and the guide's comments on Section 1, then Section 2 (related work, literature search with every reference checked).
- 2026-12-22 later: Section 2 drafted (paper/ARIA_journal_draft_S1-S2_2026-12-22.docx). NEXT: comments on S1-S2; then Sections 3 and 4 (problem formulation, system, Figure 1 redrawn).
- 2026-12-22 later: Sections 3 and 4 drafted with Figure 1 (paper/ARIA_journal_draft_S1-S4_2026-12-22.docx). NEXT: Section 5 (setup: Table 3 corpora/splits/leakage, Figure 2 protocol, metrics, statistics, Table 4 reproducibility), then Section 6 results.

## Earlier plan (DGX lab day, superseded)
## Before the lab (Ashirbad): no pendrive needed
Send yourself `D:\voice rag\aria_lab_kit_small.zip` (6.5 MB) by email / WhatsApp / Drive. Models and SLURP audio
download at the lab (`lab/get_models.py`, `lab/get_slurp_audio.py`). The USB route (`copy_to_usb.ps1`) still works.

## Lab day, 6 Oct from 3 pm: follow lab/RUNBOOK.md
unzip kit -> `setup_lab.ps1` -> `get_models.py` + `get_slurp_audio.py` (parallel) -> `lab_bench.py --skip-asr` ->
`ft_train.py` (time-boxed) -> `ft_infer.py` -> `run_asr_gpu.py` -> `pack_results.py` -> upload the zip.

## After the lab (laptop)
1. Merge `aria_lab_return\aria_journal\{cache,results,models_ft,lab}` into this folder.
2. E4/E4b with the fine-tuned Tier B: make `e4_replay.py` / `e4_system_tau.py` take the LLM list as a parameter
   (the ft model has only the "main" condition).
3. large-v3 pipeline: Tier A outcomes + features on the `cache/asr_large-v3` transcripts, routers R0-R3, E1/E2/E5.
4. J5 Tier A out-of-domain check. J6 new corpora (licence + size checks first).

## Decisions
22. Conference = aria_p3 laptop configuration; journal = this folder (Ashirbad + guide, 29 Sep).
24. Journal upgrades J1-J6 approved; lab 6 Oct from 3 pm; models downloaded 5 Oct; REFUSE examples from 57 of
    Paper 2's HR commands (40 train / 17 held out), excluding the 7 that are SLURP requests.

## Demo requirement (Ashirbad, 2 Dec)
The live demo must show the journal configuration as well:
- Whisper large-v3, the fine-tuned 7B Tier B, and routers rebuilt on large-v3.
- Build it as `aria_journal/app/`, a copy of aria_p3's demo with a "Paper 3 / Journal" switch; aria_p3 stays frozen.
- Order of work: 1. large-v3 routers. 2. Serve the fine-tuned model on CPU (merge the adapter, convert to GGUF,
  load into Ollama; the merge may need Kaggle's RAM). 3. Measure large-v3 CPU latency. 4. Build the demo.

## Paused 2026-12-02 ~21:45 (Ashirbad: "temporarily close, I'll say when to resume")
Done today:
- J1/J2 scored: results/J1/tierb_compare.csv.
- WER: results/asr/wer_compare.csv.
- Routers on large-v3: runs/{p3check,lv3_sub,lv3_full}; results/J3/routers_compare.md. p3check reproduces Paper 3
  exactly.
Resume with:
1. Paired test lv3_sub vs lv3_full (laptop). Both have the same 12,873-clip test router population; their
   predictions are in runs/*/cache/router_preds.
2. E4 full system. It first needs the fine-tuned Tier B on the large-v3 transcripts of the 600 calib + 600 test
   sample clips. This is a short RunPod job: ft_infer.py --asr large-v3 --sets calib test, plus the merged
   transcripts in the kit. The RunPod balance after the 1 Dec run is not recorded here; check it.
3. J5 Tier A out-of-domain check.
4. Later: the journal demo (see "Demo requirement").
Nothing is running: no background jobs, no Kaggle session, the RunPod pod is terminated.
- 2026-12-22 evening: code pushed to the public repo github.com/ashirbad2003-jpg/aria (paper3/ + journal/, commit 9fd4dee; see RUN_LOG). Manuscript drafts (paper/) not pushed yet: Ashirbad to decide. After new work: scripts/sync_github.py, then commit + push in D:\voice rag\aria_github. NEXT is still Section 5.
- 2026-12-25: Section 5 drafted (Table 3 corpora/splits from results/ED/corpus_table.csv, Figure 2 protocol, fallback evaluation sets, metrics, statistics, compute, Table 4 settings) -> paper/ARIA_journal_draft_S1-S5_2026-12-25.docx. NEXT: Section 6 results (RQ1-RQ5, nested commands, deployment), then 7-9, abstract, appendix A (prompt + schema), B, C.
- 2026-12-25 (end of session): S1-S5 reviewed and fixed (165 findings), references checked at source, Section 6 drafted (Tables 5-11, Figs. 3-4, 677 ledger rows, 0 unsourced, 0 similarity overlaps) -> paper/ARIA_journal_draft_S1-S6_2026-12-25.docx. NEXT: (1) resume the S6 review workflow (run wf_07254e3b-ce8, script in the session's workflows folder) and apply its fixes; (2) trim: main text S1-S6 is 10,901 words; (3) Sections 7-9, abstract, declarations, appendix A-C; (4) Ashirbad to decide: remove STOP-derived files (domains/stop/lexicon/schema/nested.json) from the public GitHub repo and its history (licence s6.1-6.2); (5) still unconfirmed references: LoRA (ICLR), RED-ACE, Wornow (PVLDB), Minkova, Prucha, VoiceAgentBench, Edu et al.; Paper 2 and ICACDS publication details pending from Ashirbad.
