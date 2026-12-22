# ARIA Paper 3 run log

Newest entries at the bottom. Times are IST (laptop clock). Seed 42 unless stated.

---

## 2026-09-25, Phase 0: environment and Paper 2 reproduction

**Folders.** Working folder is `D:\voice rag\aria_p3`. The brief names the Paper 2 copy as
`D:\voice rag\aira`; no such folder exists. The only other copy is `D:\voice rag\aria_impl`
(has its own Python 3.10 `.venv`). I treat `aria_impl` as the Paper 2 copy and have not
touched it.

**Disk before anything was installed:** D: 239.2 GB free of 273.3 GB; C: 87.8 GB free.

### 0.1 Python venv
- No Python 3.11 was installed (only 3.10.0 and 3.12.10).
- 20:48 `winget install Python.Python.3.11 --scope user` -> Python 3.11.9 (user install,
  `%LOCALAPPDATA%\Programs\Python\Python311`). ~1 min.
- `python -m venv .venv` with 3.11.9, then:
  - `pip install torch --index-url https://download.pytorch.org/whl/cpu` -> torch 2.14.0+cpu
  - `pip install faster-whisper spacy pandas numpy scikit-learn matplotlib soundfile librosa tqdm requests jiwer pyarrow`
    (pyarrow added so feature tables can be written as parquet in Phase 5)
  - ~6 min in total.
- **Deviation:** `python -m spacy download en_core_web_sm` failed with a connect timeout to
  `raw.githubusercontent.com` (it fetches a compatibility table from there). Installed the
  same model directly from the official GitHub release wheel instead:
  `pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl`.
  Loads fine (model 3.8.0 with spaCy 3.8.16).

### 0.2 Ollama
- 20:50 `winget install Ollama.Ollama` -> Ollama 0.34.4. Server answers on `http://localhost:11434`.
- Pulling `qwen2.5:3b-instruct` then `qwen2.5:7b-instruct` in the background (disk is ample).

### 0.3 Paper 2 reproduction
Backed up the Paper 2 outputs first to `results/checks/paper2_repro/original/`
(`tests/results.json`, `tests/experiment_results.json`, `data/router_model.json`), because
re-running the scripts overwrites them.

| Command | What it did | Time |
|---|---|---|
| `python tests/evaluate.py` | 69 trials (23 commands x 3 simulated conditions) | ~5 s |
| `python tests/experiments.py` | E1-E4 of Paper 2 | ~10 s |
| `python aria/calibrate.py` | refit router on the 69 simulated trials | ~5 s |
| `python scripts/paper2_latency.py` | latency: warm-up + 5 repeats of the 69 trials | ~10 s |
| three `demos/*.py` | outputs saved to `results/checks/paper2_repro/demo*.txt` | ~5 s each |

Results against section 2 of the brief:

| Paper 2 number | Brief | Re-run here | Match |
|---|---|---|---|
| Intent F1, very_noisy | 0.923 | 0.9231 | yes |
| Execution accuracy, very_noisy | 47.8% | 47.83% | yes |
| Router AUC, lexical only | 0.483 | 0.4833 (±0.278) | yes |
| Router AUC, acoustic + lexical | 0.946 | 0.9462 (±0.049) | yes |
| Router weights (7) + bias | see brief | all 8 equal to 4 d.p. | yes |
| Isotonic curve | (in router_model.json) | identical to 1e-12 | yes |
| Ordering, spoken vs dependency | (not in brief) | 6/8 vs 8/8, same as saved file | yes |
| Parse+route latency, mean | 7.5 ms | 8.58 ms (mean of 5 runs, 7.7 to 9.2) | **no** |
| Parse+route latency, p95 | 10.6 ms | 13.23 ms (mean of 5 runs, 11.8 to 15.1) | **no** |

`tests/experiment_results.json` from the re-run equals the saved Paper 2 file in every field
except the latency fields. The saved Paper 2 file itself holds 4.1 to 5.8 ms mean, which is
not 7.5 ms either, so the 7.5 / 10.6 ms figures came from a run whose output is not in this
folder. Latency depends on the machine's load. Ollama was downloading a model during
my runs, so I'll measure again when the machine is quiet (see below).

Surprise: `tests/results.json` as shipped was stale. It showed very_noisy exec accuracy
52.2%, while a fresh `evaluate.py` gives 47.8%, which agrees with `experiments.py`. The
paper number (47.8%) is the correct one.

`data/router_model.json` was restored from the backup after the calibration check, so the
Paper 2 artefact is byte-identical to what shipped.

**Latency measured again (21:15-21:18)** after the model pulls finished and with Ollama's
model unloaded: 12.06 / 12.09 / 12.17 / 12.04 ms mean and 17.2 to 17.5 ms p95 over four
repeats, so it got *slower* on a quieter machine. `Win32_Battery` reports BatteryStatus 1,
meaning the laptop is **on battery (49%)** with the Balanced power plan, so the CPU is
throttled. The first measurement (8.58 ms) was probably taken while it was still plugged
in. The parse+route latency is within a factor of about 1.6 of Paper 2's number. It
depends on the power state and is not a reproduction failure of the method. All
accuracy, AUC and weight numbers match exactly. **All timings from Phase 1 on must be
taken on mains power and logged with the power state.**

### 0.4 Environment
- `results/env.json` written by `scripts/write_env.py`: Python 3.11.9, torch 2.14.0+cpu,
  faster-whisper 1.2.1 (ctranslate2 4.8.2), spaCy 3.8.16 + en_core_web_sm 3.8.0,
  scikit-learn 1.9.1, numpy 2.4.6, pandas 3.0.6, jiwer 4.0.0, Ollama 0.34.4,
  `qwen2.5:3b-instruct` (1.9 GB, id 357c53fb659c), `qwen2.5:7b-instruct` (4.7 GB, id 845dbda0ea48).
- No CUDA (as expected). torch uses 12 threads.
- Ollama sanity call (3B, "Reply with the single word OK."): answered `OK`, 8.6 s total,
  of which 7.7 s was loading the model cold. This is a check that it works, not a latency
  measurement.
- Free disk after installs: D: 237.5 GB, C: 77.3 GB (models and Python live on C:).

### Phase 0 report
- Environment OK. Everything in the brief is installed.
- Paper 2 reproduced: F1, execution accuracy, both AUCs, all router weights and the ordering
  result match exactly. Latency does not match (8.6 to 12.1 ms mean vs 7.5 ms) because of the
  power state. See above.
- Free disk D: 237.5 GB.
- **[STOP]** Waiting for Ashirbad before Phase 1.

---

## 2026-09-25, Ashirbad approved Phases 1 and 2 (21:25)

New rules from Ashirbad for this stage:
- Any dataset up to 25 GB can be downloaded without asking. Log its size and licence here.
  Still ask before STOP and before any single download over 25 GB.
- MUSAN: download the full archive, extract only the noise folder, then delete the archive.
- Before any timing: laptop plugged in, power mode "Best performance", no sleep on AC.
  Re-run the Paper 2 latency check once in that state.

**Power settings.** Changing Windows system settings is outside what I may do, so I asked
Ashirbad to set them himself. A read-only check at 21:27 showed: on AC (BatteryStatus 2),
**AC power-mode overlay = "Best power efficiency"** (961cc777-...), and sleep on AC after
18000 s (5 h). Best power efficiency was probably also in effect during the Phase 0
latency runs, which would explain the slow numbers. From now on every timing script
records the power state (`scripts/power_state.py`), and no timing is taken until the
mode reads "Best performance".

## Phase 1: first real clip

### 1.1 `aria/asr_whisper.py` extended
- `Transcription` gains `words: [{w, p, t0, t1}]` (per-word probability and start/end in
  seconds, spoken order), plus `as_record()`, which returns the architecture's ASRResult
  `{text, words, avg_lp, min_lp, p_ns, dur_s, model}`. Everything else is unchanged
  (avg_lp, min_lp and p_ns are computed exactly as before).
- `transcribe()` also accepts a 16 kHz float32 numpy array, as well as a path. This is
  needed for the noise-mixed clips in E5. Path handling is unchanged.
- Added the L1 **speech gate**: `speech_gate(t)` returns False ("ask again") if the text is
  empty or `p_ns >= 0.8` (`GATE_NO_SPEECH`).
- The self-test now also prints the gate result and the per-word list.

### 1.2 First real clip
`python -m aria.asr_whisper "<timers_and_such>\train-real\0ce08778-..._prompt-202_19.wav" small.en`
(16 kHz mono PCM16, 3.78 s). The first run also downloaded `Systran/faster-whisper-small.en`
from Hugging Face: 2 min 7 s wall time in total, including the download. Output is saved in
`results/checks/phase1_first_clip.txt`:

- transcript `'convert 94 degrees Fahrenheit to Celsius'`, 6 words
- avg_logprob −0.4155, **min_logprob −0.7155 (below avg, as required)**, no_speech_prob 0.1248
- `simulated False`, speech gate pass
- per-word p: convert 0.489, 94 0.972, degrees 0.860, Fahrenheit 0.920, to 0.969, Celsius 0.983

Surprise: the least confident word is the *trigger* verb ("convert"), not a number. This is
the kind of role-dependent signal the aligned features are meant to capture.

Harmless warning: HF Hub cache symlinks are unsupported on this Windows account, so the model
files are copied rather than linked. This only costs disk space.

### 1.3 Timing (base.en vs small.en on 20 clips)
Script ready (`scripts/time_asr.py`: one warm-up clip not counted, int8, beam 5, word
timestamps on, VAD off, seed 42 for clip choice, power state recorded). **Not run yet**,
because the power mode is not "Best performance" yet.

## Phase 2: datasets

Raw data lives under `D:\voice rag\datasets\` (outside the repo). D: had 238 GB free before
the downloads started. Tools written for this phase:
- `scripts/fetch.py`: resumable parallel HTTP range downloader (N parts, MD5 check).
- `scripts/http_zip.py`: reads members of a *remote* zip over HTTP ranges, so we download
  only the part we need. `extract-spans` fetches the central directory once and then
  contiguous runs of members, so it makes very few requests.
- `scripts/build_manifests.py`: manifests plus `results/checks/dataset_counts.csv`, with an
  on-disk duration cache.

Network notes: `raw.githubusercontent.com` refuses connections on this network, while
`github.com` works (repos were cloned with git). **Zenodo throttles**. A single connection
gets ~0.3-0.9 MiB/s, so 8 parallel range connections were used (~3 MiB/s). The first version
of the Timers extraction (two small GETs per clip, 8 threads) drew **HTTP 429** from Zenodo
after ~150 clips. I stopped it and replaced it with span mode (5 large GETs in total). No data
was lost: every member is CRC-checked.

| Corpus | Official source (verified 2026-09-25) | Licence | Size on server | What was taken |
|---|---|---|---|---|
| SLURP audio | zenodo.org/records/4274930, `slurp_real.tar.gz` | CC BY-NC 4.0 (audio; Zenodo shows "Other (Non-Commercial)"). Research use only, **do not redistribute audio** | 3,918,185,662 B (3.65 GiB) | full `slurp_real`, MD5 9efc0f05...cade513 **OK**. `slurp_synth` not taken |
| SLURP text | github.com/pswietojanski/slurp @ 8eb16545 (2022-04-20) | CC BY 4.0 (text) | small | `dataset/slurp/{train,devel,test}.jsonl`, `metadata.json` |
| Timers and Such v1.0 | zenodo.org/records/4623772, `timers-and-such-v1.0.zip` | **CC0 1.0** (LICENSE file in the zip; Zenodo shows "Other (Open)") | 13.1 GB (mostly synthetic speech) | only `{train,dev,test}-real/` + their CSVs + demographics + LICENSE: 2,157 members, 187.7 MiB actually downloaded |
| RIRS_NOISES | openslr.org/28 (mirror openslr.trmal.net) | Apache 2.0 | 1,311,166,223 B | full zip, `testzip` clean, extracted (simulated_rirs 60,007 files, real_rirs_isotropic_noises 419, pointsource_noises 846). Zip kept |
| MUSAN | openslr.org/17 (mirror openslr.trmal.net) | CC BY 4.0 | 11,086,114,085 B | see below |
| STOP | dl.fbaipublicfiles.com/stop/stop.tar.gz (link from fairseq `examples/audio_nlp/nlu`) | **Meta "STOP Dataset License Agreement"** (custom) | **51,032,752,216 B (47.5 GiB)** | **not downloaded**: over the 25 GB limit and needs licence acceptance. See the report |
| Svarah | huggingface.co/datasets/ai4bharat/Svarah | CC BY 4.0 | ~1.1 GB, 3 parquet files (`data/test-0000{0,1,2}-of-00003.parquet`) | **not downloaded**: gated, so Ashirbad must log in and accept |

**STOP probe.** To measure the host's speed and learn the archive layout, I fetched the
first 30 MB of `stop.tar.gz` with one range request. Single-connection speed was 3.7 MB/s.
The archive starts `./LICENSE.txt`, `./stop/train/alarm_train/00000001.wav` ..., so train
audio comes first and the test split sits somewhere later. The first file is the licence,
which reads "By accessing the STOP Dataset you hereby agree to the terms". Accepting it is
Ashirbad's decision, so I deleted the probe bytes straight away and went no further.
Terms that matter for us: research use (NLU) only; no redistribution of the data except
**up to 10 audio clips per publication**; no derivative works of the dataset; no speaker
identification; no race/ethnicity/age/gender prediction; Meta can require deletion at any time.

### SLURP manifest (`data/manifests/slurp.jsonl`, 72,394 clips)
- One row per recording (clip). `id` = file stem. `device` = `headset` if the file ends
  `-headset.flac`, else `far_field`. `speaker_id` = `usrid` from `metadata.json`, present for
  **every** clip (174 speakers in total).
- **Fix 1 (gold intent).** The raw `intent` field drops the scenario prefix in 229
  utterances (1,548 clips): "query" instead of "weather_query", "joke" instead of
  "general_joke", and so on. `gold_intent` is set to the canonical `scenario_action`, which
  gives exactly **60 intents** (all 60 appear in train). The raw field is kept as `intent_raw`.
- **Fix 2 (dropped clip).** `audio-1502309360-headset` is listed under two different train
  utterances ("compose an email to aran" / "compose an email to parisa"), so it has no
  single gold label. Both rows were dropped. 72,396 recordings are referenced; 72,395
  distinct files exist; 72,394 rows are kept.
- Gold slots come from `sentence_annotation` (`[type : value]`): 55 slot types. 539
  utterances repeat a slot type, and those values are stored as lists. `gold_entities`
  keeps the ordered pairs.
- Checks (`results/checks/manifest_checks.txt`): every clip's audio exists, and no
  `slurp_id` spans two splits.
- **Recordings per utterance:** 4.38 clips on average (median 4, min 1, max 116), or 2.52
  recording sessions (a headset + far-field pair of one take counts once). 30,893 of 34,662
  headset clips have a far-field twin of the same take.
- **Devices:** headset 34,662 clips, far-field 37,732.
- **Speakers are NOT disjoint across the official splits:** 136 of 142 test speakers and
  134 of 137 dev speakers also appear in train. The official split is by utterance text
  (`slurp_id`), not by speaker.

**Calibration split (deviation, needs approval).** The brief says to hold out 20% of train
*speakers* when speaker ids exist. For SLURP that conflicts with the rule that all
recordings of one `slurp_id` stay in one split. With 33 of 166 speakers held out (seed 42),
3,042 of 11,514 train utterances have recordings on both sides, so either the leakage rule
breaks or 6,329 recordings (12.5% of train) must be dropped. The calibration split would
then hold only ~9% of train. Worse, a speaker-disjoint calibration split would not mimic
the official test split, which shares its speakers with train. I therefore built the
manifest with the brief's own fallback: **calibration = 20% of train utterances by
`slurp_id` (seed 42)**, the same design as SLURP's official splits. This gives train
9,209 utterances / 40,493 clips and calib 2,303 / 10,133. Asking Ashirbad to confirm. If he
prefers the speaker rule, regenerating the manifest takes one command.

### Timers and Such manifest (`data/manifests/timers.jsonl`, 2,151 clips)
- Real speech only. Gold intent and slots come from the `semantics` column (4 intents:
  SetTimer, SetAlarm, SimpleMath, UnitConversion). `gold_text` = `transcription` (digits,
  e.g. "set the alarm for 9:45AM"). Slot string values are stripped (`' times '` -> `'times'`).
- Speaker ids exist (`speakerId`; dev speakers are named "anonymousN"). **The official splits
  are speaker-disjoint** (0 overlap), so the calibration split follows the brief:
  **20% of train speakers (15 of 74, seed 42)**.
- `device` = null (not recorded). `scenario` = intent.

### MUSAN (noise only)
- `musan.tar.gz` downloaded with 8 parallel parts in 49.4 min. The size equals the server's
  Content-Length (11,086,114,085 B). OpenSLR publishes no MD5, but tar read the whole gzip
  stream without error.
- `tar -xzf musan.tar.gz musan/noise` (2 min 17 s, exit 0) -> **930 WAVs, 6.23 h, all
  16 kHz** (free-sound 843 + sound-bible 87, plus README/ANNOTATIONS/LICENSE files). The
  README says "932 recordings, 6 h 7 min". Only 930 WAVs are in the archive, so I'm noting
  the gap rather than guessing why.
- **Archive deleted** afterwards, as instructed. D: free after Phase 2: 225 GB.

### Counts (from `results/checks/dataset_counts.csv`; hours from the audio headers)

| Corpus | Split | Utterances | Clips | Speakers | Hours |
|---|---|---|---|---|---|
| SLURP | train | 9,209 | 40,493 | 160 | 32.16 |
| SLURP | calib | 2,303 | 10,133 | 144 | 8.07 |
| SLURP | dev | 2,033 | 8,690 | 137 | 6.90 |
| SLURP | test | 2,974 | 13,078 | 142 | 10.25 |
| Timers and Such (real) | train | 1,295 | 1,295 | 59 | 1.52 |
| Timers and Such (real) | calib | 345 | 345 | 15 | 0.40 |
| Timers and Such (real) | dev | 271 | 271 | 11 | 0.29 |
| Timers and Such (real) | test | 240 | 240 | 10 | 0.28 |

SLURP total: 16,519 utterances, 72,394 clips, 174 speakers, 57.38 h. Mean clip length 2.85 s
(p95 5.21 s). Timers total: 2,151 clips, 95 speakers, 2.49 h (1,860 distinct gold texts,
mean clip length 4.17 s).

### Power state at the end of Phase 2 (22:50)
Read-only check: on AC, **sleep on AC now "never"** (Ashirbad changed it), but the
**power-mode overlay is still "Best power efficiency"** for both AC and battery (961cc777-...
in `ActiveOverlayAcPowerScheme`). So Phase 1.3 timing and the Paper 2 latency re-check
**have not been run**. Both will run as soon as the mode reads "Best performance".

### Phase 2 report
- Done: SLURP (real audio + text), Timers and Such (real subset), RIRS_NOISES, MUSAN noise.
  Manifests exist for SLURP and Timers.
- Waiting for Ashirbad:
  1. **STOP**: 47.5 GiB archive (over 25 GB) under Meta's own licence. Needs his licence
     acceptance and a download decision.
  2. **Svarah**: gated on Hugging Face. He logs in and accepts, then I download (~1.1 GB).
  3. **SLURP calibration split**: confirm the `slurp_id`-grouped hold-out (see above).
  4. **Power mode** -> Best performance, then I run the Phase 1.3 timing and the Paper 2 latency check.
- **[STOP]** before Phase 3.

---

## 2026-09-25 22:50, power mode fixed; Phase 1.3 timing and the Paper 2 latency re-check

Ashirbad changed the power settings. A read-only check before timing gave: on AC,
`ActiveOverlayAcPowerScheme` = **best_performance**, sleep on AC = never. No Ollama model
was loaded and no downloads or other Python jobs were running.

### Paper 2 latency re-check (`scripts/paper2_latency.py`, 69 trials, warm-up + 5 repeats)
| Run | mean ms | p50 ms | p95 ms |
|---|---|---|---|
| 1 | 4.021 | 3.664 | 6.060 |
| 2 | 3.722 | 3.794 | 5.591 |
| 3 | 3.680 | 3.534 | 5.534 |
| 4 | 3.719 | 3.628 | 5.752 |
| 5 | 3.704 | 3.464 | 5.603 |
| **mean** | **3.769** | | **5.708** |

Paper 2 reported 7.5 ms mean / 10.6 ms p95. The re-run is ~2x *faster*, and it agrees with
the latencies stored in the shipped `tests/experiment_results.json` (4.1-5.8 ms mean,
5.4-8.0 ms p95). Conclusion: the Phase 0 slowdown (8.6-12.1 ms) came from the
"Best power efficiency" mode, not the code. The 7.5 / 10.6 ms figure is from some other run
and was not reproduced on this machine. The paper can quote 3.8 / 5.7 ms as this laptop's
measurement (i5-12500H, Best performance, on AC). History of all runs:
`results/checks/paper2_repro/latency_history.jsonl`.

### Phase 1.3: seconds per clip (`scripts/time_asr.py`, int8, beam 5, word timestamps, no VAD)
20 random clips per corpus (seed 42), one warm-up clip not counted, models pre-downloaded so
load time excludes the download. Output: `results/asr/timing_phase1.csv`.

| Clips from | Model | s/clip mean | p50 | p95 | Audio in the 20 clips | RTF | Load s |
|---|---|---|---|---|---|---|---|
| SLURP | base.en | 0.645 | 0.642 | 0.668 | 50.0 s | 0.258 | 1.35 |
| SLURP | small.en | 1.738 | 1.720 | 1.877 | 50.0 s | 0.696 | 1.15 |
| Timers (real) | base.en | 0.572 | 0.571 | 0.596 | 78.4 s | 0.146 | 1.23 |
| Timers (real) | small.en | 1.669 | 1.665 | 1.717 | 78.4 s | 0.425 | 1.17 |

Observations:
- small.en costs ~2.7-2.9x base.en per clip.
- Time per clip is nearly independent of clip length: Timers clips are 57% longer in total
  yet decode slightly faster per clip. Whisper encodes a fixed 30 s window per clip, so
  **the Phase 3 estimate must be made per clip, not per second of audio**.
- These runs used faster-whisper's default CPU threading (one decoder, `cpu_threads=0`,
  i.e. the CTranslate2 default). The 200-clip throughput test in Phase 3 should also
  try more threads or 2-3 parallel workers on the 12-core CPU before extrapolating.
  Recorded as a Phase 3 to-do, not tested yet.

---

## 2026-09-25 ~23:00, Ashirbad's decisions after Phase 2

1. **STOP:** Ashirbad accepts Meta's STOP Dataset License Agreement (research use only; no
   redistribution beyond 10 clips per paper; no speaker identification or demographic
   prediction; delete on request). Download the full archive with resume, keep only
   **test audio + all text/annotation files**, check free space >= 1.5x the extraction
   size before extracting, then delete the archive.
2. **SLURP calibration split approved:** 20% of train sentences, all recordings of a sentence
   together. RESULTS_FOR_PAPER must state that SLURP results are *seen-speaker* and that
   Timers and Such gives the speaker-disjoint result.
3. **Svarah:** Ashirbad logs in to Hugging Face himself. `HF_HOME` goes on D:
   (`D:\voice rag\hf_home`). I set it per process in `scripts/get_svarah.py`, not as a
   Windows-wide variable. If his token sits in the default location, `HF_TOKEN_PATH` points
   there.
4. **Phase 3:** the 3-hour limit is lifted **for the ASR pass only** (resumable, on AC).
   Throughput test with 1/2/3 workers first, pick the fastest, keep small.en/int8/beam 5.
   Order: SLURP dev ~2,000 -> SLURP test all -> SLURP train ~12,000 -> SLURP calib ~4,000
   -> Timers all -> STOP test <= 5,000 -> Svarah all. E5 noise is mixed in memory later
   (Phase 8). Start without waiting, and do Phase 4 on SLURP dev in parallel.

## Phase 3: ASR pass

### 3.1 ASR plan (`scripts/make_asr_plan.py` -> `data/manifests/asr_plan.json`, seed 42)
SLURP samples are drawn by sentence (`slurp_id`), stratified by scenario with
proportional-by-clips allocation. Every recording of a sampled sentence is kept, so the
device mix is kept too.

| Stage | Corpus/split | Clips | Sentences | Headset / far-field | Audio h |
|---|---|---|---|---|---|
| 1 | SLURP dev (sample) | 2,041 | 466 | 977 / 1,064 | 1.63 |
| 2 | SLURP test (all) | 13,078 | 2,974 | 6,281 / 6,797 | 10.25 |
| 3 | SLURP train (sample) | 12,074 | 2,693 | 5,769 / 6,305 | 9.45 |
| 4 | SLURP calib (sample) | 4,072 | 946 | 1,932 / 2,140 | 3.23 |
| 5 | Timers and Such (all real) | 2,151 | – | – | 2.49 |
| 6 | STOP test | <= 5,000 | pending download | | |
| 7 | Svarah (all) | pending download | | | |

All 18 scenarios appear in every SLURP stage.

### 3.2 Throughput test (`scripts/run_asr.py --throughput --n 200`, 23:10-23:27)
The same 200 random SLURP plan clips (seed 42) for each configuration. 12 physical cores
are split between the workers. The clock starts after every worker has loaded and warmed
up. On AC, Best performance. Output: `results/asr/throughput_phase3.json`.

| Workers x threads | Wall s (200 clips) | Clips/hour | Wall s/clip | Decode s/clip per worker |
|---|---|---|---|---|
| 1 x 12 | 367.6 | 1,959 | 1.838 | 1.838 |
| 2 x 6 | 283.0 | 2,544 | 1.415 | 2.828 |
| **3 x 4** | **255.8** | **2,815** | **1.279** | 3.821 |

**Chosen: 3 workers x 4 threads.** For comparison, one worker with faster-whisper's default
threading ran at 1.738 s/clip in Phase 1 (~2,070 clips/h), so 12 threads in one worker is
slightly *slower* than the default.

**Surprise (reproducibility): only 166/200 transcripts are identical across the three
configurations.** With int8 on CPU the arithmetic depends on how the work is split
across threads, and beam search sometimes goes a different way. A smoke test on 6 clips
showed the same thing (5/6). Consequence: the whole pass uses one fixed configuration
(3 x 4). The E5 re-runs and the latency measurements must use the same configuration, and
the paper should say that transcripts are reproducible only for a fixed thread
configuration. Still to check: whether 3 x 4 is bit-stable run to run. The main pass
re-decodes the 200 throughput clips, which lets me compare them later with
`cache/asr_throughput/w3_t4.jsonl`.

### 3.3 Estimate (a plan, not a result)
At 2,815 clips/h: stages 1-5 = 33,416 clips ~ **11.9 h**, STOP test 5,000 ~ 1.8 h, Svarah
unknown until its manifest exists (clip count unknown). Total roughly 14-16 h, somewhat
more because Phase 4 and the STOP download/extraction share the machine.

### 3.4 Started
23:27 `python scripts/run_asr.py --workers 3 --threads 4` (background, log
`cache/asr/_runner.log`, cache `cache/asr/<corpus>.jsonl`). Progress lines are appended
below every 2,500 clips. 23:28 STOP download started in parallel:
`scripts/fetch.py https://dl.fbaipublicfiles.com/stop/stop.tar.gz ... --parts 12 --no-join`
(47.53 GiB; parts are kept and streamed to tar, so there's no second 51 GB copy).

## Phase 4: Tier A (SLURP, first pass, running alongside ASR)

Live ASR rate while the STOP download (12 connections) and Tier A builds share the CPU:
**2,220 clips/h** measured over 3 min at 23:35 (total CPU ~87%), against 2,815 in the quiet
test. ASR `secs` per clip in this pass therefore include contention. The per-stage latency
for the paper is measured separately in Phase 8.

### 4.0 Normaliser (`aria/normalise.py`)
One function for gold text, ASR text, WER and slot values: lowercase; £/$/€ and % to words;
thousands separators; hyphens split; number words to digits (incl. "a hundred", "one
hundred and five"); ordinals ("fifth", "5th") to digits; spoken years ("nineteen ninety",
"twenty twenty five"), but only when the first half is 13-20, so clock times like
"twelve thirty" stay times; clock times with am/pm to 24 h ("five pm", "5 p.m.",
"7.30pm", "seven thirty pm" -> 17:00/19:30); "at seven thirty" -> "at 7:30"; "five
o'clock" -> 5:00; punctuation stripped. A time *without* am/pm stays as said (no safe 24 h
choice). 30 random dev pairs: `results/checks/normalisation_sample.csv`. By eye, every
gold/ASR difference in the sample is a genuine recognition error, e.g. "cancel alarm" ->
"until alarm", or "details" -> "me too" on a far-field clip. None is a normalisation
artefact ("1 p.m." and gold "one pm" both -> 13:00).

### 4.1 SLURP Tier A (`aria/tier_a.py`, `scripts/tier_a_build.py slurp`, 1 min 14 s)
- Induced from **train only** (9,209 utterances; calib held out). Gold slot values located in
  the normalised text: 9,069 of 9,117 (48 not found, 0.5%). Those tokens count as ARG and
  are excluded from trigger mining.
- **Trigger lexicon:** per intent, lemmas ranked by z-scored log-odds ratio with an
  informative Dirichlet prior (alpha0 = 1000, background = all train), counted once per
  sentence, min count 5, z > 0. **k tuned on dev gold text** (grid 3/5/10/15/20/30/50/100 ->
  `results/tierA/slurp_k_tuning.csv`): intent accuracy rises from 0.424 (k=3) to 0.540
  (k=50) and is flat after that, so **k = 50**.
- Intent decision: sum of the trigger z-weights of matched lemmas; highest total wins (ties
  -> more frequent intent in train); NO_PARSE if no trigger matches. This scoring rule is
  my choice; the brief doesn't specify one.
- **Gazetteer:** 2,964 slot values from train, kept when the string is annotated as a slot
  in >= 50% of its occurrences in train ("slotness", fixed, not tuned). Slot type = the most
  frequent type for that value among the types the predicted intent allows. Normaliser
  patterns add clock times (-> time) and month+day (-> date). Longest match wins.
- **Required slots (>= 90% of an intent's train examples): none on SLURP.** The highest
  presence is 0.865 (transport_ticket/transport_type), then 0.862
  (qa_definition/definition_word) and 0.861 (qa_currency/currency_name). 33 of 60 intents
  have no slot type in even half their examples. **So `u` is constant 0 on SLURP** under the
  brief's rule. I did not change the threshold. This needs flagging, not a silent fix.
- D1 saved: `domains/slurp/lexicon.json` (version b8883a877949) and `domains/slurp/schema.json`.

Dev results so far (`results/tierA/dev_accuracy.csv`):

| Input | Unit | n | Intent acc | y_exec | NO_PARSE |
|---|---|---|---|---|---|
| gold text | utterance | 2,033 | 0.5401 | 0.3468 | 0.0123 |
| ASR text (first 320 dev clips) | clip | 320 | 0.5281 | 0.3094 | 0.0125 |
| &nbsp; headset | clip | 151 | 0.5629 | 0.3642 | 0.0066 |
| &nbsp; far-field | clip | 169 | 0.4970 | 0.2604 | 0.0178 |
| gold text, same 320 clips | clip | 320 | 0.6656 | 0.4688 | 0.0000 |

Per scenario (gold text), intent accuracy runs from 0.098 (general) and 0.196 (music) up to
0.821 (lists) and 0.825 (weather). The Phase 4 checkpoint (y_exec on dev ASR text in
20-90%) is on track: 0.309 on the first 320 clips. It will be re-scored on all 2,041
dev clips once stage 1 finishes.

### 4.1b SLURP Tier A revised (23:50-00:05)
- Inspecting parses showed the summed **z-score** weighting lets frequent shared words
  outvote the discriminative verb. Example: "please remove any alarms that I have set" ->
  alarm_query, because "alarm" has z = 23.7 there while "remove" has 10.5 for alarm_remove.
  The brief says to mine triggers "by log-odds ratio" with min count 5, and that count floor
  is exactly the guard a raw log-odds ranking needs. So I added the statistic to the
  **dev-only** tuning: rank and weight by the log-odds ratio delta itself, or by its z-score.
  Grid: `results/tierA/slurp_k_tuning.csv` (stat x k in 3..1000).
- **Chosen: delta, k = 100** (dev gold intent 0.6896, against 0.5401 for the best z-score
  setting). It levels off: k = 100/200/1000 give identical results, because every lemma
  with count >= 5 is already in. Lexicon version 3f6036713c6f.
- The normaliser changed in between (4.0b below). Re-induction took 80 s.

### 4.0b Normaliser additions (from the Timers data; applied identically everywhere)
Negative numbers ("-148", "negative 12" -> "minus 148"); spoken decimals ("39 point 5" ->
39.5); fractions as decimals rounded to 2 places, handled *before* number words so "third"
is not read as the ordinal 3 ("one and one-third" -> 1.33, "two-thirds" -> 0.67, "a
quarter" -> 0.25, "three and a half" -> 3.5, digit forms "1/3", "2 1/2"). Clock phrases
are left alone ("half past five", "half an hour", "a quarter past nine"). Numeric slot
values compare at 2 decimals, because Timers' gold writes 1/3 as 0.3333 in two dev rows
and as 1.33 elsewhere.

### 4.2 Timers and Such Tier A (`scripts/tier_a_build.py timers`)
- **Intent:** induced lexicon, same method. Chosen stat = delta, k = 3 (dev gold intent 1.000).
- **Slots: corpus-specific numeric slot grammar** (`fill_timers` in `aria/tier_a.py`). This
  is a deviation from "gazetteer + normaliser", with the reason: Timers' slots are
  structured numbers, and the slot type of "5" depends on the unit word after it, which a
  value gazetteer cannot see. The vocabularies come from train (20 unit names, 4 operators).
  Rules: number + hour/minute/second -> hours/minutes/seconds; clock time -> 12 h
  alarm_hour + alarm_minute, with am_or_pm from the spoken "am/pm" (raw text) or the 24 h
  form; SimpleMath -> first two numbers (a leading "minus" is a sign) plus the operator
  between them; UnitConversion -> amount (with sign), unit1/unit2 in order, except that a
  unit named *before* the amount is the target ("how many inches are in 256 cm").
- **Defaults** (induced): the value a slot takes when it is *not spoken*, where train agrees
  >= 90% (min 5 cases). This gives SetTimer hours/minutes/seconds = 0 and nothing else.
- **Required slots:** all 3 slots of every intent (present in 100% of train). `u` = 1 when a
  required slot was not found in the text, where a default-covered slot only counts if
  *nothing* was found ("set a timer").
- Dev gold text: **intent 1.000, y_exec 1.000, NO_PARSE 0** (271 utterances). Tier A is exact
  on clean Timers text, so every Timers failure on ASR text will be recognition-driven.
  Warning for the checkpoint: Timers' y_exec on ASR text could come out above 90%. That
  will be checked when stage 5 (Timers ASR) is done.
- 2026-09-26 00:30 ASR stage 1 slurp/dev finished this run: 2041/2041 clips cached, 0 failed

### 2026-09-26 00:30, ASR stage 1 done (SLURP dev, 2,041 clips) -> dev WER and the Phase 4 checkpoint
- Stage 1 took 23:27-00:30 (63 min, ~1,950 clips/h with the STOP download and Tier A work
  sharing the CPU). No failed clips. One clip decoded to an empty transcript. That crashed
  the Tier A lemmatiser (spaCy rejects an empty token), so `analyse()` now returns an empty
  parse for an empty transcript, which gives NO_PARSE.
- **Dev WER** (`scripts/wer.py` -> `results/asr/wer.csv`, jiwer on normalised text): **20.73%**
  over 13,568 reference words. **Headset 14.49%**, **far-field 26.28%**. Sentence error rate:
  56.8% / 47.3% / 65.6%.
- **[CHECKPOINT] Tier A y_exec on dev ASR text = 0.3586** (2,041 clips), inside 20-90%, so
  I carry on.

| Input | n | Intent acc | y_exec | NO_PARSE |
|---|---|---|---|---|
| dev gold text (distinct utterances) | 2,033 | 0.6896 | 0.4407 | 0.0123 |
| dev ASR text (all stage-1 clips) | 2,041 | 0.5894 | **0.3586** | 0.0269 |
| &nbsp; headset | 977 | 0.6448 | 0.4063 | 0.0287 |
| &nbsp; far-field | 1,064 | 0.5385 | 0.3148 | 0.0254 |
| gold text of the same 2,041 clips | 2,041 | 0.6943 | 0.4757 | 0.0250 |

The recogniser costs Tier A 10.5 points of intent accuracy and 11.7 points of y_exec on the
same clips (0.694 -> 0.589, 0.476 -> 0.359). The gap between intent accuracy and y_exec
(~23 points on ASR text) is the Paper 2 effect on real speech.

### Phase 5 prep
- Risk classes (`scripts/risk_tags.py` -> `domains/<corpus>/risk.json`): read = the action
  only returns information; write = changes state or triggers an action. **SLURP: 27 read,
  33 write** (write includes play_*, iot_*, volume, music settings/likes, taxi/ticket/order,
  set/remove/add/send/post). Timers: SetTimer, SetAlarm write; SimpleMath, UnitConversion read.
- Feature code `aria/features.py` (alignment by difflib over per-word normalised tokens), R3
  encoder `aria/router_p3.py` (**1,132 parameters, asserted**), and trainer
  `scripts/train_router.py` are written. A code-path dry run on dev data only goes to the
  scratchpad, not `results/`.

### Phase 5/7 code (00:30-00:45; nothing run on test, no LLM calls yet)
- `scripts/build_features.py slurp` on the clips cached so far (dev 2,041 + first test clips):
  20 s per 2,300 clips. **Alignment: 0 failed tokens of 15,528.** 54 tokens (0.35%) were
  aligned only through a many-to-many block (e.g. parser "17:00" <- words "5", "p.m."). Both
  counts are in `results/checks/alignment.csv`. The table is rebuilt once each ASR stage
  finishes.
- Router dry run (`scripts/train_router.py` driven by a scratchpad wrapper, dev clips only,
  throwaway pseudo-split, output to the scratchpad): every path runs (R0-R3, lambda,
  label ablation, tau per class, bootstrap, bundles). **Those numbers are not results and
  are not reported.**
- Tier B (`aria/tier_b_local.py`, appended, HR code untouched): `build_plan_schema` (D1 ->
  JSON schema: type in PLAN/REFUSE[/CLARIFY], intent enum, slots per D1; a slot is
  categorical when its train values repeat, i.e. <= 25 distinct values and >= 5 occurrences
  per value, not numeric), `build_prompt` (intents with one train example each, slots per
  intent, defaults, REFUSE/CLARIFY rules), `_validate_plan` (second check: known intent,
  slots allowed for that intent), `SchemaTierB` (Ollama `/api/chat`, `format` = schema,
  temperature 0, seed 42; `constrained=False` for the ablation). SLURP prompt ~2,600
  tokens, Timers ~360.
  Categorical slots: SLURP email_folder, meal_type, order_type, player_setting,
  timeofday, transport_agency, transport_type; Timers am_or_pm, op, unit1, unit2.
  **The Tier B latency test waits until the ASR pass is finished**, so the LLM and Whisper
  don't compete for the CPU and distort both timings.
- 2026-09-26 00:41 ASR progress: stage 2 slurp/test 459/13078 clips cached; 2500 clips this run at 2031 clips/h
- 2026-09-26 01:04 Svarah: Ashirbad logged in (token stored under `D:\voice rag\hf_home`, HF
  account "ashi2003"). The download then failed with **403 GatedRepoError "not in the
  authorized list"**: the dataset is gated "auto" and this account has not yet agreed to its
  terms on the dataset page. A watcher polls access every minute and runs
  `scripts/get_svarah.py` once access is granted.
- 01:08 Ashirbad agreed to the Svarah terms on Hugging Face (account ashi2003). Access was
  granted automatically, the watcher started `scripts/get_svarah.py` (HF_HOME =
  `D:\voice rag\hf_home`), and the 3 parquet files downloaded to
  `D:\voice rag\datasets\svarah\hf` (1.1 GB, 10 min).
- **Svarah manifest** (`data/manifests/svarah.jsonl`): **6,656 clips, 9.61 h**, one split
  ("test"), 16 kHz, mean clip 5.20 s (median 4.21, max 29.87), no empty transcripts. The
  audio was written once from the parquet bytes to `D:\voice rag\datasets\svarah\audio\`.
  `gold_intent` = null. **No speaker-id column exists** (columns: audio, duration, text,
  gender, age-group, primary_language, native_place_state, native_place_district,
  highest_qualification, job_category, occupation_domain), so `speaker_id` = null. The dataset
  card says 117 speakers, but I cannot group clips by speaker, and I do not infer speakers
  from file names. Speakers' primary languages cover 19 languages (Nepali 599 clips ... Sindhi 138).
  The demographic columns stay in `meta` untouched. Only primary_language may be used (as an
  accent breakdown in E5b).
- ASR plan regenerated: stage 7 = Svarah, 6,656 clips. Stage 6 (STOP) is still waiting for
  its manifest.
- 2026-09-26 01:38 ASR progress: stage 2 slurp/test 2959/13078 clips cached; 5000 clips this run at 2287 clips/h

## 2026-09-26 01:41-03:00, STOP: download, check, extract, manifest
- **Download:** `stop.tar.gz`, 51,032,752,216 B, 12 range parts in 134 min (1.4-8.9 MiB/s).
  The total equals the server's Content-Length. Meta publishes no checksum, but the listing
  pass then read the whole gzip stream without error (15.1 min, 692,017 members), which
  checks integrity end to end.
- **Archive layout** (from `datasets/stop/listing.tsv`): stop/train 12.92 GiB, stop/eval_0+1
  3.50 GiB, stop/test_0 4.02 GiB, stop/test_1 3.70 GiB, stop/manifests 0.09 GiB,
  stop_tts (synthetic) 34.39 GiB.
- **Kept:** test_0 + test_1 audio, plus every text/annotation file of the natural-speech
  data (`stop/manifests/{train,eval,test}.tsv`, 40 per-domain `manifest.tsv`, LICENSE.txt):
  77,614 files, 7.83 GiB. `stop_tts/` was skipped entirely. Its only non-audio files are
  16 TTS speaker lists, which are not annotations of our utterances.
- **Space check before extracting:** free on D: 174.4 GiB >= 1.5 x 7.83 = 11.7 GiB, so
  extracted (21.7 min). **All 12 archive parts deleted** afterwards. D: free: 214 GB.
- **Final STOP size on disk: 8.1 GB** (`D:\voice rag\datasets\stop\extracted`).

### STOP manifest quirks (checked, not guessed)
1. The global `manifests/test.tsv` names test_0's folders `<domain>_test_0/`, but on disk
   they are `<domain>_test/` (test_1 is consistent). The first build therefore found no
   audio for all 37,802 test_0 rows.
2. Global vs per-domain manifests (the per-domain ones sit next to the audio) disagree on
   ~20k rows per take. Checked: **the intent/slot label sequences are identical in all
   40,101 disagreeing rows. Only the rendering of the words differs** (per-domain =
   spoken form "six AM", "thirty mins", no punctuation; global = written form "6:00am",
   "30 mins", punctuation). 34,469 of the pairs are identical after our normaliser. Whisper
   (small.en) on 24 disagreeing files: 21 ties, 3 closer to the global text, 0 closer to
   the per-domain text.
3. Decision: use the **official global manifests** with the test_0 path fixed. 1,930 audio
   files that appear only in per-domain manifests (983 test_0 + 947 test_1) are ignored,
   because they are not in the official test list.
4. **No speaker id** in STOP. The manifests carry only gender and native-speaker flags, and
   I do not copy either into our manifest: nothing needs them, and the licence forbids
   demographic prediction. Recordings of one utterance are grouped by
   `utt_key` = normalised words + label sequence, because the two takes' written forms
   sometimes differ.
5. A shell heredoc collapsed `\1` into a control character in my path-fix regex; found
   and fixed, then all code was scanned: no other control characters.

### STOP counts (`data/manifests/stop.jsonl`, `results/checks/dataset_counts.csv`)
| Split | Utterances | Clips | Audio | Hours |
|---|---|---|---|---|
| train (text only, for the lexicon) | 100,085 | 120,929 rows | no | – |
| dev = eval (text only, for tuning k) | 15,153 | 33,387 rows | no | – |
| **test** | **33,183** | **75,640** (test_0 37,802 + test_1 37,838) | yes | **70.08** |

Test gold parses: 16.9% of distinct parses contain more than one intent (nested).

### ASR plan stage 6 (STOP test)
Sampled by utterance (both takes kept), stratified by domain, seed 42: **5,003 clips, 2,202
utterances, 806 nested-intent clips, 4.61 h**; alarm 921, navigation 784, reminder 750,
weather 731, timer 555, music 533, messaging 391, event 338. Stages 1-5 are unchanged.

### 02:55 ASR throughput has dropped: CPU throttling
- With nothing else running, the pass decodes **~1,480-1,660 clips/h** (3-min window: 1,480;
  01:38-02:50 average: ~1,660), against 2,815 in the quiet 200-clip test at 23:10.
- Diagnosis: the 3 workers are the only load (each ~4 cores busy), power mode is still
  best_performance on AC, but Windows reports **% Processor Performance = 67.7% (~2.1 GHz,
  below the 2.5 GHz base)**. That points to thermal/power throttling after ~3.5 h of
  sustained all-core load. Temperatures cannot be read without admin rights.
- Consequence: the remaining ~36k clips need **~18-23 h**, not the ~12 h estimated at the
  start. Nothing is lost, since the pass resumes. For the paper: the Phase 3 throughput
  figure (2,815 clips/h) is a cool-machine number. The per-stage latency in Phase 8 must be
  measured on a cool machine, with the processor-performance counter logged beside it.
- 2026-09-26 03:11 ASR progress: stage 2 slurp/test 5459/13078 clips cached; 7500 clips this run at 2009 clips/h
- ~03:10 Ashirbad set the laptop fan profile to Performance. Measured right after:
  **% Processor Performance 110-111%** (was 67.7%) and **ASR 2,616 clips/h** over 150 s (was
  ~1,480-1,660). The slowdown was thermal. Remaining ~36.8k clips ~ 14 h at this rate. Timing
  runs from now on also need fan profile = Performance (Ashirbad sets it; I can only read
  the processor-performance counter, which I now log with the timings).
- 2026-09-26 04:06 ASR progress: stage 2 slurp/test 7959/13078 clips cached; 10000 clips this run at 2147 clips/h
- 2026-09-26 05:02 ASR progress: stage 2 slurp/test 10459/13078 clips cached; 12500 clips this run at 2236 clips/h
- 2026-09-26 05:58 ASR progress: stage 2 slurp/test 12959/13078 clips cached; 15000 clips this run at 2303 clips/h
- 2026-09-26 06:00 ASR stage 2 slurp/test finished this run: 13078/13078 clips cached, 0 failed
- 2026-09-26 06:55 ASR progress: stage 3 slurp/train 2381/12074 clips cached; 17500 clips this run at 2343 clips/h
- 2026-09-26 07:52 ASR progress: stage 3 slurp/train 4881/12074 clips cached; 20000 clips this run at 2376 clips/h
- 2026-09-26 08:48 ASR progress: stage 3 slurp/train 7381/12074 clips cached; 22500 clips this run at 2407 clips/h
- 2026-09-26 09:47 ASR progress: stage 3 slurp/train 9881/12074 clips cached; 25000 clips this run at 2418 clips/h
- 2026-09-26 10:39 ASR stage 3 slurp/train finished this run: 12074/12074 clips cached, 0 failed
- 2026-09-26 10:47 ASR progress: stage 4 slurp/calib 307/4072 clips cached; 27500 clips this run at 2428 clips/h
- 2026-09-26 11:46 ASR progress: stage 4 slurp/calib 2807/4072 clips cached; 30000 clips this run at 2436 clips/h
- 2026-09-26 12:16 ASR stage 4 slurp/calib finished this run: 4072/4072 clips cached, 0 failed

## 2026-09-26 12:16-12:45, Phases 5-6 on SLURP (all SLURP ASR done: 31,265 clips, 0 failed)
ASR stages: test 00:30-06:00, train 06:00-10:39, calib 10:39-12:16 (2,400-2,700 clips/h after
the fan fix). Stage 5 (Timers) started 12:16.

### SLURP WER (`results/asr/wer.csv`; "train" = official train, i.e. our train + calib)
| Split | Clips | Ref words | WER | Headset | Far-field |
|---|---|---|---|---|---|
| dev (sample) | 2,041 | 13,568 | 20.73% | 14.49% | 26.28% |
| test (all) | 13,078 | 83,354 | **20.88%** | **14.35%** | **26.88%** |
| train+calib (sample) | 16,146 | 103,025 | 20.87% | 14.45% | 26.67% |
Three clips decoded to an empty transcript (0.01%).

### Phase 5: features (`scripts/build_features.py slurp`, 3 min)
31,265 clips -> `cache/features/slurp.parquet`, 203,497 words -> `cache/seq/slurp.npz`.
**Alignment: 0 failed tokens of 202,204.** 788 tokens (0.39%) were aligned only through
many-to-many blocks (`results/checks/alignment.csv`). Summary per split:
`results/checks/feature_summary.csv`. Speech gate: 3 of 31,265 clips fail (all in the train
and calib samples).

| Split | Clips | y_exec | y_intent | NO_PARSE |
|---|---|---|---|---|
| train | 12,074 | 0.4411 | 0.6131 | 0.0151 |
| calib | 4,072 | 0.3251 | 0.5499 | 0.0169 |
| dev | 2,041 | 0.3586 | 0.5894 | 0.0269 |
| test | 13,078 | 0.3652 | 0.5989 | 0.0148 |

`u` is 0 on every SLURP clip (no required slots at the 90% rule, see 4.1).

### Train labels are in-sample for Tier A -> cross-fitted variant added (deviation, flagged)
Tier A's lexicon, gazetteer and required-slot table are induced from the train split, so
train clips are parsed in-sample: router-population y_exec is 0.448 on train vs 0.331 on
calib and 0.371 on test. A router trained on these rows learns from optimistic outcomes.
The brief does not cover this. Following rule 7, I **kept the brief's design as the main
run** and added a sensitivity variant, without replacing anything: `scripts/crossfit_train.py`
builds a Tier A for each of 5 folds of train utterances (by slurp_id, seed 42) from the
other 4 folds, with the same dev-chosen settings (delta, k=100, min count 5, alpha0 1000,
slotness 0.5), and parses the held-out fold's ASR text. Out-of-fold train y_exec: 0.3445
(population 0.352, n=11,816), in line with calib and test. Routers trained on those rows =
variant "crossfit" (`--crossfit`; rows tagged `variant` in every E1/E2 CSV; bundles
`router_*_crossfit.json`). 2 min 21 s + 10.8 min.

### Phase 6 / E1-E2: SLURP routers (`scripts/train_router.py slurp`, 10.3 min)
Population = speech gate passed and parsed: train 11,891, calib 4,003, test 12,885. Fit on
train; isotonic and tau on calib; everything below on test. Bootstrap: 1,000 resamples of
test *sentences* (all recordings of a slurp_id together). R3 = 5 seeds (42-46), mean +- std.
Main AUC = raw score (ranking). Brier/ECE = isotonic-calibrated score.

| Model (y_exec, lambda 1) | AUC [95% CI] | Brier | ECE | Silent failures at 10 / 20 / 30% escalation |
|---|---|---|---|---|
| R0 lexical (5) | 0.7442 [0.7229, 0.7641] | 0.1912 | 0.0308 | 0.5423 / 0.4581 / 0.3792 |
| R1 + global (8) | 0.7554 [0.7357, 0.7744] | 0.1885 | 0.0267 | 0.5399 / 0.4542 / 0.3771 |
| R2 + aligned (11) | 0.7645 [0.7450, 0.7826] | 0.1855 | 0.0264 | 0.5392 / 0.4525 / 0.3736 |
| R3 + CNN (1,132 params), 5 seeds | **0.8170 +- 0.0032** (seed 42: [0.7995, 0.8327]) | 0.1651 | 0.0284 | 0.5350 / 0.4459 / 0.3607 |

Silent failures at a fixed escalation rate are shares of all routed test clips. The
base failure share is 0.629 (1 - 0.371).

Paired bootstrap (`results/E1/pvalues.csv`): R0->R1 dAUC +0.0112 (p < 0.001); R1->R2 +0.0092
(p < 0.001); R2->R3 +0.0510 (p < 0.001). Silent failures at 20% escalation: R0->R1 -0.0047
(p < 0.001), R1->R2 -0.0014 (p = 0.20, n.s.), R2->R3 -0.0069 (p < 0.001).
**Cost-weighted loss:** lambda 2 or 4 changes nothing measurable (R2 AUC 0.7640/0.7636 vs
0.7645; R3 means 0.8173/0.8150 vs 0.8170).

**E2 labels** (`results/E2/metrics.csv`, scored on y_exec): R1 trained on y_intent AUC 0.7313
vs y_exec 0.7554 (dAUC +0.0240, p < 0.001); R2 0.7389 vs 0.7645 (+0.0256, p < 0.001).
Calibration is far worse with intent labels (ECE 0.2029 / 0.2012 vs 0.0267 / 0.0264),
because the intent-trained system is calibrated to believe intent-correct = success.
**Paper 2 gap on real speech** (`results/E2/gap.csv`): Tier A on all 13,078 test clips has
intent accuracy 0.5989 but y_exec 0.3652, so **23.4% of test clips are silent-failure
candidates** (right intent, wrong execution).

**Crossfit variant:** R0 0.7463, R1 0.7578, R2 0.7655, R3 5-seed mean 0.8191. Every model is
within 0.003 AUC of the brief version, and all significance conclusions are unchanged
(R1->R2 silent@20% becomes p = 0.038). **The in-sample Tier A labels do not distort the
router here.**

**Thresholds (surprise):** with c_sf = 5, c_fe = 1, the optimal thresholds on calib are high
(global 0.77-0.83; read 0.70-0.74, write 0.77-0.91), and **the router escalates 95-98% of test
commands** (silent-failure rate 0.1-1.0%, false escalation 32-36%). Reason: routing to
Tier A only pays when P(success) > c_sf/(c_sf + c_fe) = 5/6, and Tier A succeeds on only
37% of commands, so calibrated scores seldom get that high. Even at c_sf = 2 (break-even
2/3), 81-90% is escalated. Whether that is sensible depends on Tier B's accuracy and cost
(E4). The per-class tau uses the *same* costs for read and write, as specified, so the write
tau is not guaranteed to be stricter. Under c_sf = 2 it is lower than the read tau for R2
and R3. Full grid: `results/E1/taus.csv`.
- 2026-09-26 12:49 ASR progress: stage 5 timers/all 1235/2151 clips cached; 32500 clips this run at 2431 clips/h
- 2026-09-26 14:10 ASR stage 5 timers/all finished this run: 2144/2151 clips cached, 7 failed
- 2026-09-26 14:22 ASR stage 5 timers/all finished this run: 2151/2151 clips cached, 0 failed

## 2026-09-26 14:10-14:40, Timers and Such: ASR done, Phase 4 checkpoint, Phases 5-6
- ASR stage 5 finished 14:10: 2,144 / 2,151 clips. **7 clips failed** with
  "mkl_malloc: failed to allocate memory" / "could not create a memory object", all at
  12:34:47. That is exactly when my first cross-fit router run exhausted RAM (a loader bug
  that re-read a compressed array once per clip; fixed). So the cause was me, not the audio.
  Re-run 14:21 with 1 worker x 4 threads (the same 4 threads per model as the main pass):
  7/7 done. **Timers: 2,151 / 2,151.** The main pass moved on to stage 6 (STOP) at 14:10.
- **Determinism fix.** Two builds of Timers' lexicon gave different version hashes. Cause:
  ties in the trigger ranking were ordered by Python's per-process string-hash
  randomisation, so a top-k cut inside a tie could change. Now sorted by (-weight, lemma).
  Timers then gave the same version on two builds (77ec3710c0a5). SLURP's version changed
  3f6036713c6f -> f57e4b1ba5bc. I checked that the new lexicon parses **all 31,265 SLURP clips
  identically** (intent and slots), and that rebuilt SLURP features, labels and word
  sequences are **bit-identical** (max abs diff 0 on all 14 columns; arrays equal), so every
  SLURP result above is unaffected. Old files kept as `cache/features/slurp_v3f60.parquet`
  and `cache/seq/slurp_v3f60.npz`. SLURP routers are re-run under the new version for
  provenance (below).
- **Timers WER** (`results/asr/wer.csv`): all 7.32%; train 7.23%, calib 6.76%, dev 7.77%,
  **test 8.11%**.
- **[CHECKPOINT] Timers Tier A y_exec on dev ASR text = 0.8376** (271 clips), inside 20-90%,
  so I carry on. Intent 0.9852, NO_PARSE 0.0074; gold text 1.000 / 1.000.
- Features: 2,151 clips, 0 failed tokens. 6.2% of tokens were aligned many-to-many (clock
  times and numbers). y_exec by split: train 0.856, calib 0.867, dev 0.838, test 0.879.
  `u` = 1 on 7-11% of clips. Cross-fitted train (5 folds by speaker): y_exec 0.857, i.e. no
  in-sample optimism on Timers.

### Timers routers (`scripts/train_router.py timers`, brief; 3.3 min). SPEAKER-DISJOINT result
Population: train 1,276, calib 338, **test 235 (24 failures, y_exec 0.898)**. Bootstrap by clip.

| Model | AUC [95% CI] | Brier | ECE | Silent @10% / 20% esc |
|---|---|---|---|---|
| R0 | 0.9276 [0.8406, 0.9916] | 0.0269 | 0.0060 | 0.0255 / 0.0128 |
| R1 | 0.9716 [0.9354, 0.9968] | 0.0326 | 0.0237 | 0.0213 / 0.0085 |
| R2 | 0.9763 [0.9458, 0.9969] | 0.0299 | 0.0185 | 0.0213 / 0.0085 |
| R3 (5 seeds) | 0.9734 +- 0.0080 | 0.0299 | 0.0187 | 0.0179 / 0.0060 |

Paired bootstrap: R0->R1 +0.0449 (p = 0.224), R1->R2 +0.0046 (p = 0.178), R2->R3 (seed 42)
-0.0124 (p = 0.556). **None significant with 24 test failures.** Labels (E2): y_exec beats
y_intent by +0.1532 (R1, p = 0.008) and +0.1587 (R2, p = 0.002). The intent-trained routers
pick tau = 0 (Tier A intent accuracy is 0.9957 in the population), route everything to
Tier A and let through 10.2% silent failures. lambda 2/4: no consistent effect. Tier A on all
240 test clips: intent 0.9750 vs y_exec 0.8792 -> 9.6% silent-failure candidates.
Taus are unstable on this small calib set (~39 failures): for R0, tau_read 0.85 vs
tau_write 0.01. Crossfit variant: R0 0.9294, R1 0.9718, R2 0.9781, R3 (seed 42) 0.9603, with
the same pattern.
- 2026-09-26 14:48 ASR progress: stage 6 stop/test 1591/5003 clips cached; 35000 clips this run at 2279 clips/h
- 14:34-15:05 SLURP provenance re-run under lexicon f57e4b1ba5bc (cross-fitted train rebuilt,
  then both router variants): **all 56 SLURP metric rows reproduce exactly** (max |old-new| =
  0 for AUC, Brier, ECE, silent@20%, risk silent-failure rate), R3 seeds included. The
  router pipeline is deterministic end to end. Bundles now carry lexicon_version f57e4b1ba5bc.

## 2026-09-26 14:35-15:00, STOP Tier A (Phase 4) while STOP ASR runs
- `scripts/tier_a_build.py stop`: induced from 100,085 train utterances (text only; one row per
  `utt_key`); 4,846 of 176,743 gold slot values (2.7%) not located in the normalised text.
  Tuned on dev (= STOP eval, gold text, 15,153 utterances). **Chosen: delta, k = 200. Dev gold
  intent 0.6768, y_exec 0.2657, NO_PARSE 0.0005** (`results/tierA/stop_k_tuning.csv`). 68
  top-level intents; gazetteer 36,780 values; 26 intents have a required slot.
- STOP y_exec is low even on gold text because top-level slot values are long phrases (nested
  sub-parses are flattened into the value, e.g. SL:DATE_TIME_RECURRING "for six am every
  day"), and exact multiset equality is needed.
- **The checkpoint cannot be run as written for STOP:** there is no STOP dev audio (only test
  audio was kept, as instructed), so "y_exec on dev ASR text" does not exist. Proposal for
  Ashirbad below.
- Risk tags (`domains/stop/risk.json`): 30 read (GET_*, UNSUPPORTED_*), 38 write.

## 2026-09-26 15:05, E3 (gold parses + HR case study) -> `results/E3/order.csv`
- `aria/executor.py`: `order_intents` / `run_plan` take an optional per-command `precedence`
  map (default: the HR table, so Paper 2 behaviour is unchanged. The HR row below reproduces
  Paper 2's 6/8 vs 8/8).
- `scripts/e3_order.py gold`. Dependency: a nested intent is an input of the intent whose slot
  contains it, so it must run first. Spoken position of an intent = its first own word (a word
  under it that is not inside a nested intent). Mock handler: a step fails if any of its inputs
  has not run yet, and a command executes correctly iff every step succeeds.

| Source | Unit | Nested | Spoken order violates dependency | Exec correct (spoken) | Exec correct (dependency) |
|---|---|---|---|---|---|
| STOP test gold parses | utterance | 5,822 of 33,183 | **0.9919** | 0.0081 | 1.0000 |
| STOP test gold parses | clip | 11,990 of 75,640 | 0.9922 | 0.0078 | 1.0000 |
| HR case study (Paper 2 pool, typed) | command | 8 | 0.2500 | 0.7500 | 1.0000 |

STOP by number of intents: 2 intents 0.9904 (n = 4,886), 3 intents 1.000 (846), 4+ 1.000 (90).
In STOP almost every nested command names the outer action first ("what's the weather *at
home*"), so spoken-order execution almost never works. The few exceptions put the nested
entity first ("tell *my mom* I'm late").
The ASR-parse half of E3 needs a parser that recovers nesting from ASR text. Design pending
(see below).

## 2026-09-26 14:55, BUG in the R3 encoder (padding leak) -> all routers re-run
- Found while checking that the saved bundles reproduce the logged metrics: R0-R2 matched
  exactly, but R3 scored one clip at a time gave test AUC 0.8144 against 0.8158 logged. Cause:
  in a padded batch, conv layer 2 saw layer 1's activations at *padding* positions (layer 1
  output there is relu(bias + edge terms), not 0), so a short clip's score depended on the
  other clips in its batch (max |single - batched| = 0.266 in probability). The architecture
  means per-sequence processing with zero padding at each layer. **Fix** (`aria/router_p3.py`):
  multiply each conv output by the word mask before the next layer/pooling. After the fix,
  single vs batched agree to 3e-8; still 1,132 parameters.
- Every R3 number logged above (SLURP 0.8170 +- 0.0032 etc.; Timers 0.9734 +- 0.0080) was
  produced with the bug and is **superseded** by the re-run below. R0-R2 are unaffected, but
  the whole script is re-run so every CSV row comes from one code state. Old files kept:
  `cache/router_logs/metrics_before_r3fix.csv`, `pvalues_before_r3fix.csv`.
- `aria/router_p3.py` also gained `RouterBundle` (load a D2 bundle, raw score, isotonic,
  tau) for the replay experiments (E4, E5, traces). R0-R2 bundles reproduce the logged test
  AUCs exactly.

## E5a preparation (`scripts/e5_snr.py prepare`)
- 1,000 SLURP test clips (seed 42): 458 headset, 542 far-field. Per clip and condition: a
  MUSAN noise file (930) with a seeded offset for SNR 20/10/5/0 dB, and one real RIR (218
  files matching `*rir*` in real_rirs_isotropic_noises) for the reverb condition. Plan stored
  in `data/manifests/e5_snr_plan.json`. Audio is corrupted in memory only.
- Check on 50 clips: the SNR achieved (speech gain estimated by least squares, because the
  anti-clipping scale applies to the whole mixture) is within +-0.26 dB of target at every
  level (mean error <= 0.004 dB). The RIR condition keeps the clip's RMS.
- The ASR for E5 (5,000 decodes, ~2 h, same 3 x 4 configuration) starts after the main pass.
- 14:57-15:25 all routers re-run with the fixed encoder (SLURP and Timers, brief and crossfit;
  9.0 / 9.9 / 3.5 / ~3.5 min). **R0-R2: all 28 rows identical** (max |dAUC| = 0). R3 5-seed
  means, before -> after: SLURP brief 0.8170 -> **0.8183 +- 0.0015**; SLURP crossfit
  0.8190 -> 0.8209 +- 0.0033; Timers brief 0.9734 -> **0.9744 +- 0.0088**; Timers crossfit
  0.9724 -> 0.9714. lambda variants are within 0.002. Conclusions unchanged: SLURP R2->R3
  +0.0515 (p < 0.001); Timers R2->R3 -0.0131 (p = 0.568). R3 seed-42 routing at c_sf = 5
  on SLURP: global tau 0.73 -> escalation 0.9208, silent 0.0075, false esc 0.2990; risk
  (read 0.73 / write 0.96) -> 0.9492 / 0.0052 / 0.3250. RESULTS_FOR_PAPER updated.
- 2026-09-26 15:48 ASR progress: stage 6 stop/test 4091/5003 clips cached; 37500 clips this run at 2293 clips/h
- 2026-09-26 16:08 ASR stage 6 stop/test finished this run: 5003/5003 clips cached, 0 failed

## 2026-09-26 16:08, STOP ASR done (stage 6): 5,003 / 5,003 clips, 0 failed (14:10-16:08)
- **STOP test WER 4.57%** over 37,556 reference words (sub 3.3%, del 0.5%, ins 0.7%;
  sentence error rate 21.7%; no empty transcripts). STOP is read-style speech, far cleaner
  than SLURP (20.9%).
- Features built (`cache/features/stop.parquet`, 43 s): 0 failed alignment tokens of 37,660,
  1.2% aligned many-to-many.
- **Nothing else run on STOP yet:** its router split, checkpoint and ASR-side E3 wait for
  Ashirbad's decision on the two STOP design questions (router data from the transcribed
  test clips; nested Tier A for E3).
- Stage 7 (Svarah, 6,656 clips) started at 16:08.
- 2026-09-26 16:46 ASR progress: stage 7 svarah/all 1588/6656 clips cached; 40000 clips this run at 2310 clips/h
- 2026-09-26 17:46 ASR progress: stage 7 svarah/all 4088/6656 clips cached; 42500 clips this run at 2319 clips/h

## 2026-09-26 ~18:00, Ashirbad approved both STOP proposals ("yeah bro go ahead")
1. STOP router data = the 5,003 transcribed STOP test clips, split by utterance (seed 42)
   60/20/20 -> `scripts/stop_split.py` -> `data/manifests/stop_router_split.json`: train
   3,003 clips / 1,311 utterances, calib 1,001 / 449, **test (held-out evaluation) 999 / 442**.
   STOP's Tier A was induced from STOP's official train *text*, so none of these clips were
   seen by Tier A (no in-sample issue, and no crossfit variant needed). `build_features.py`
   applies the split map. The checkpoint uses the non-evaluation 80%.
2. E3 on ASR text: extend STOP's Tier A to detect nested intents (next section).

### [CHECKPOINT] STOP Tier A on ASR text (non-evaluation 80%, 4,004 clips)
**y_exec 0.2637** (intent 0.6444, NO_PARSE 0.0035), inside 20-90%, so I carry on. By split:
train 0.2764, calib 0.2258, test 0.2452.

### STOP routers (`scripts/train_router.py stop`, 4.4 min; population test 999, y_exec 0.245)
| Model | AUC [95% CI] | Brier | ECE |
|---|---|---|---|
| R0 | 0.7443 [0.6818, 0.8037] | 0.1580 | 0.0687 |
| R1 | 0.7356 [0.6690, 0.7976] | 0.1688 | 0.0724 |
| R2 | 0.7853 [0.7231, 0.8385] | 0.1575 | 0.0815 |
| R3 (5 seeds) | **0.8576 +- 0.0068** (seed 42: 0.8442 [0.7845, 0.8894]) | 0.1258 | 0.0458 |
Paired bootstrap (clusters = utterances): R0->R1 -0.0084 (p = 0.314); **R1->R2 +0.0494 (p =
0.002)**; R2->R3 +0.0586 (p < 0.001). Labels: y_exec beats y_intent by +0.0985 (R1, p = 0.002)
and +0.1111 (R2, p < 0.001); the intent-trained routers are badly calibrated (ECE 0.37).
**On STOP's clean read speech (WER 4.6%), global acoustic features add nothing, but the
argument-aligned ones do.** lambda: R2 unchanged; R3 lambda 2/4 lower at seed 42 (0.794 /
0.759).

### E5c transfer (`scripts/e5_transfer.py` -> `results/E5/transfer.csv`)
SLURP-trained bundles (own scaler, weights, isotonic, global tau at c_sf = 5) applied unchanged
to STOP features (lexical features from STOP's own lexicon) on the held-out 999 clips, vs the
STOP-trained bundle of the same model:

| Model | Trained on | AUC | Brier | ECE | Mean score (true 0.245) | tau | Escalation | Silent failure |
|---|---|---|---|---|---|---|---|---|
| R1 | SLURP | 0.6730 | 0.1877 | 0.1195 | 0.3617 | 0.79 | 0.9910 | 0.0030 |
| R1 | STOP | 0.7356 | 0.1688 | 0.0724 | 0.2480 | 0.76 | 0.9850 | 0.0040 |
| R2 | SLURP | 0.7038 | 0.1836 | 0.1231 | 0.3683 | 0.79 | 0.9900 | 0.0030 |
| R2 | STOP | 0.7853 | 0.1575 | 0.0815 | 0.2493 | 0.79 | 0.9650 | 0.0090 |
| R3 | SLURP | 0.7416 | 0.2460 | 0.2384 | 0.4836 | 0.73 | 0.8388 | **0.1111** |
| R3 | STOP | 0.8442 | 0.1325 | 0.0504 | 0.2443 | 0.81 | 0.9660 | 0.0100 |

Transfer keeps part of the ranking (-0.06 to -0.10 AUC) but not the calibration. The SLURP
R3 is over-confident on STOP and, at its own tau, lets 11.1% silent failures through (vs 1.0%
with a STOP-trained router). A new domain needs at least re-calibration.
- 2026-09-26 18:50 ASR progress: stage 7 svarah/all 6588/6656 clips cached; 45000 clips this run at 2322 clips/h
- 2026-09-26 18:52 ASR stage 7 svarah/all finished this run: 6656/6656 clips cached, 0 failed

## 2026-09-26 18:52, ASR pass complete (all 7 stages: 51,075 clips) -> Phase 7 latency test
- The main runner exited normally after stage 7 (Svarah 6,656/6,656, 0 failed).
- E3 on STOP ASR text, first run (detector k = 50, theta = 4, dev edge F1 0.5633): the grid
  optimum sat at the edge of both grids. An extended dev-only grid gives an interior optimum
  at **k = 100, theta = 5 (F1 0.5705)**. Grids widened in `scripts/e3_nested.py` and E3 is
  re-run (below). First-run numbers for the record: nested structure recovered for
  22.6% of 806 gold-nested clips from ASR text (23.1% from gold text); 97.5% of
  predicted-nested commands violate dependency in spoken order; executed correctly
  0.0% spoken vs 22.6% dependency.

### Phase 7.3: Tier B latency (`scripts/tierb.py latency slurp`, quiet machine, 18:53-19:00)
20 timed calls per model on SLURP test ASR transcripts (seed 42), after 1 warm-up call. Ollama
`/api/chat`, structured output (`format` = D1 JSON schema), temperature 0, seed 42. Prompt v1
~2,416 tokens (60 intents + one train example each). Output: `results/tierb/latency_phase7.csv`.

| Model | Mean s/call | p50 | p95 | Max | Warm-up (load + first prompt) | Output tokens |
|---|---|---|---|---|---|---|
| qwen2.5:3b-instruct | **5.47** | 4.97 | 9.87 | 10.57 | 44.3 s | 38.6 |
| qwen2.5:7b-instruct | **5.55** | 5.23 | 8.39 | 8.65 | 92.5 s | 17.7 |

Both are far under the brief's 30 s limit for 7B. The 7B is not slower per call because it
writes shorter answers. (The power reading in the CSV was taken just before the calls, while
the CPU was idle, so its 59-60% is an idle clock, not throttling.)

**Finding: prompt v1 makes the model over-cautious.** Answer types in the 20 calls: 3B 8 PLAN /
4 REFUSE / 6 CLARIFY / 2 invalid; 7B 4 PLAN / 10 REFUSE / 6 CLARIFY. Ten 7B answers were
inspected: clear in-scope commands were refused ("Can you please book train tickets for two
for this Friday?" -> REFUSE although transport_ticket exists; "Set the alarm off" -> REFUSE;
"Speak loudly" -> REFUSE) or questioned ("Show me my meetings" -> CLARIFY). Some inputs really
are unusable (Whisper hallucination "Please also subscribe to our channel" on a play_music
clip). **Proposal: revise the prompt on SLURP DEV clips only** (2,041 transcribed dev clips
exist; the test sample stays untouched), pick 3B vs 7B on dev, then run the stratified
600-clip test sample. **[STOP] Waiting for Ashirbad** before any prompt revision or the big run.

## 2026-09-26 19:05-19:30, Phase 8 per-stage latency (quiet machine) -> `results/latency.csv`
`scripts/latency.py`: 500 random SLURP test clips (seed 42), one command at a time. Power
before: AC, best_performance, CPU 85.2%.

| Stage | Unit | Mean | p50 | p95 |
|---|---|---|---|---|
| ASR (small.en int8 beam 5, 1 worker x 4 threads) | s/clip | **1.8021** | 1.7013 | 1.9371 |
| Tier A parse + features (spaCy cache cleared) | ms/clip | **1.7282** | 1.6755 | 2.8946 |
| Route R2 (logistic + isotonic + risk tau) | ms/clip | 0.0123 | 0.0118 | 0.0129 |
| Route R3 (1D-CNN + isotonic + risk tau) | ms/clip | 0.1723 | 0.1593 | 0.2283 |
| Tier B (Phase 7 test, 20 calls) | s/call | 3B 5.47 / 7B 5.55 | 4.97 / 5.23 | 9.87 / 8.39 |

**Reproducibility note:** this 1-worker x 4-thread decode reproduced the Phase 3 transcript
(3 workers x 4 threads) for **430/500 clips (86%)**. Earlier, 15/15 matched between two
3 x 4 runs. faster-whisper int8 on CPU is therefore reproducible for a fixed process
configuration, but not across configurations. The 7 Timers clips re-decoded at 14:21 used
1 x 4.

## Svarah WER and E5b (accent) -> `results/asr/wer.csv`, `results/E5/accent_*.csv`
- **Svarah WER 9.45%** (6,656 clips, 69,507 ref words; sub 5.7%, del 1.4%, ins 2.4%;
  sentence error 44.4%; 16 empty transcripts). By primary language
  (`accent_wer_by_language.csv`): lowest Hindi 5.88% (256 clips), highest Bodo 14.03% (402).
- Feature distributions vs SLURP test headset (two-sample KS; `accent_features.csv`,
  histograms in `accent_hist.csv`): avg_lp mean -0.4285 vs -0.4402 (KS 0.147); min_lp -0.8317
  vs -0.8004 (KS 0.134); p_ns 0.0754 vs 0.0456 (KS 0.158). For scale, SLURP far-field vs
  headset: KS 0.191 / 0.190 / 0.139.
- Does confidence still flag errors? AUC for "clip recognised exactly" (`accent_confidence_auc.csv`):

| Group | Clips correct | avg_lp | min_lp | p_ns (reversed) |
|---|---|---|---|---|
| Svarah | 55.6% | 0.5516 | **0.7454** | 0.5133 |
| SLURP test headset | 54.9% | 0.6297 | **0.7556** | 0.5335 |
| SLURP test far-field | 37.1% | 0.7136 | 0.7799 | 0.6108 |

  min_lp keeps its error-flagging power on Indian-accented English. avg_lp loses most of it.
  Caveat: Svarah utterances are longer (mean 5.2 s) read/spontaneous sentences, not
  commands, so WER and the feature levels are not accent-only comparisons.
- Also running now: E3 re-run with the extended detector grid, and E5a ASR (5,000 corrupted
  decodes, ~2 h).

---

## 2026-09-26 ~19:30, Ashirbad's answers and the plan from here (recorded as given)

**A. Tier B:** yes to all three, with one change: the big run happens on a college lab PC,
not this laptop.
1. Prompt revision now, on SLURP dev only. Max 3 versions, each logged with its dev scores
   (correct-plan rate, REFUSE rate, CLARIFY rate). A few worked examples from SLURP train are
   allowed. REFUSE = clearly outside the 60 intents. CLARIFY = the transcript is unusable or
   a required slot is missing. Freeze the final prompt before touching the test sample. Log
   "prompt v1 over-refused in-scope commands" as a finding. May run alongside E5a (accuracy,
   not speed).
2. Choose from dev data, but run both models. Report 3B vs 7B on dev. The lab run uses both.
3. Re-time 3B and 7B on this laptop with the frozen prompt, 20 dev calls each, only after E5a
   and E3 finish and the machine is quiet. The earlier 5.5 s tie was probably because 7B
   mostly refused (short outputs). This laptop timing is the latency the paper reports.
4. Lab kit in `D:\voice rag\aria_p3\lab_kit\`: Tier B code, frozen prompt and schema; text-only
   inputs (ids, transcripts, gold) for the 600-clip stratified test sample and the two
   200-clip ablations (no CLARIFY; no schema); `run_lab.py` (checks Ollama and prints model
   digests; writes CPU/GPU/RAM/OS to `env_lab.json`; runs all jobs for both models at
   temperature 0, resumable, same cache format as `cache/tierb/`); `README_LAB.txt` (Windows
   steps, standalone Ollama zip without admin rights, copying the model files from USB so
   nothing is re-downloaded); the model files for both Qwen tags (or the exact folder to
   copy) with their digests.
5. `import_lab_results.py`: check that digests match and no ids are missing, then merge into
   `cache/tierb/`.

**B. Fixes before any number is final in RESULTS_FOR_PAPER.md.**
1. Cluster bootstrap: redo all p-values and CIs resampling whole utterances (slurp_id on
   SLURP, utterance id on STOP), not clips. Log old vs new.
2. R3 ablation: the same encoder with the log-p channel removed (X = duration, gap, roles
   only), 5 seeds, same protocol. Report next to R2 and R3.
3. R3 everywhere as mean +- std over 5 seeds, never the best seed.
4. Timers: speaker-disjoint 5-fold CV over all Timers real clips pooled (isotonic fitted inside
   each fold) for R0-R3 and exec-vs-intent labels; mean +- std; keep the official-split
   numbers too.
5. E3 framing: the main result is on ASR parses. Nested detection is the bottleneck (dev edge
   F1 0.571, full recovery on test), ASR barely affects it, and nested commands therefore
   belong on Tier B. The gold-parse 99% / 0.8% / 100% is labelled "upper bound / motivation".
6. E5b: per-first-language WER with the number of speakers and clips per group, and 95% CIs.
   Groups with < 5 speakers are indicative only. Mention the 16 empty Svarah outputs as
   speech-gate cases.
7. Limitations section in RESULTS_FOR_PAPER.md: SLURP splits share speakers (seen-speaker);
   STOP router split is by utterance within STOP test; Whisper int8 CPU is not fully
   repeatable (86% transcript match) and all experiments use one frozen ASR cache; Svarah's
   sentence style differs from SLURP, so the WERs aren't directly comparable.

**C. Remaining after E5a and E3 finish (no Tier B needed).**
1. E5a: AUC, ECE, WER and silent-failure rate per SNR level and for reverb, router not retrained.
2. E5c transfer: SLURP-trained R1/R2 on STOP vs the STOP-trained router.
3. The lambda ablation (1, 2, 4) and risk-tiered vs global tau (c_sf = 2, 5, 10) on SLURP, if
   not already done.
4. Figures (300 dpi PNG + CSV each) in `results/figures/`: ROC and reliability (E1), SNR curve
   (E5a), feature distributions (E5b).

**D. After the lab run.**
1. Import the lab results, then E4: cost curve over tau, global vs risk tau, with/without
   CLARIFY, 3B vs 7B, system y_exec, escalation rate and latency (laptop timing).
2. `results/traces.json`: 6 real test clips (2 Tier A successes, 2 silent failures caught by
   the router, 1 Tier B recovery, 1 CLARIFY).
3. Final RESULTS_FOR_PAPER.md, then zip `results/` and `domains/` as `aria_p3_results.zip`.

**Order:** A1 now -> B1-B7 while E5a/E3 run -> A3 and A4-A5 once the machine is quiet -> C ->
tell Ashirbad when the lab kit is ready -> D after the lab.

## 2026-09-26 19:30-19:45, B5/B6/B7 text, E3 re-run, prompt dev under way
- **E3 re-run** (extended grid K 5..500, theta 0.5..10, dev only): chosen k = 100, theta = 5,
  **dev edge F1 0.5705**. On the 5,003 STOP ASR clips: structure recovered for **20.1%** of 806
  gold-nested clips (gold text of the same clips: 19.9%); 452 predicted-nested; 97.6% of
  those violate dependency in spoken order; executed correctly spoken 0.0% vs dependency
  20.1%. The earlier grid-edge setting (k = 50, theta = 4) gave 22.6% on test. **It is not
  used**, because the setting is chosen on dev, not test. Optimisation note: detector
  induction was rewritten to count once and cut per k, with a cached per-word normaliser
  (the first version re-parsed 100k train parses per grid point).
- **B6** (`scripts/e5_accent.py`): per-first-language WER with speaker counts and 95% CIs.
  Svarah has no speaker id; the 8 demographic fields give **115 distinct profiles vs 117
  speakers** on the card, so a profile is used as a *speaker proxy* (labelled). CIs:
  1,000 resamples of speakers within the group (seed 42). Groups with < 5 speakers,
  indicative only: Kashmiri (4), Sindhi (2). 16 empty outputs, noted as speech-gate cases.
- **B5, B7:** E3 section of RESULTS_FOR_PAPER rewritten (ASR parses = main result, gold parses
  = upper bound / motivation; nested commands belong on Tier B). Limitations section added.
- **E5a paused at 19:21** (564 of 5,000 decodes cached) because Tier B prompt development on
  the same CPU ran at ~4 min per call while Whisper used all cores. It resumes from its
  cache after the prompt work.
- **Prompt development (A1), first two versions, qwen2.5:3b-instruct, 60 SLURP dev clips**
  (router population, seed 42; `results/tierb/prompt_dev.csv`):

| Prompt | Correct plan | Intent correct | PLAN | REFUSE | CLARIFY | Invalid |
|---|---|---|---|---|---|---|
| v1 | 0.0167 | 0.2000 | 0.2500 | 0.1667 | **0.5333** | 0.0500 |
| v2 (decision rules + 8 train examples) | 0.0167 | **0.4167** | **0.7167** | 0.0333 | 0.0500 | **0.2000** |

  **Finding: prompt v1 over-refused in-scope commands** (only 25% PLAN; 53% CLARIFY, 17% REFUSE).
  v2 fixes that (72% PLAN) and doubles intent accuracy, but almost no plan is fully right.
  Diagnosis of v2's intent-correct plans: invented slots (e.g. `timeofday: "this am"` on
  unrelated commands), paraphrased values ("Miami" for "miami florida"), and slots that D1
  does not allow for the chosen intent (the 20% invalid, rejected by `_validate_plan`).
  **v3 (last allowed version):** prompt rules "add a slot only if its value is literally in
  the command; copy it exactly; most commands have 0-2 slots", plus 2 train examples with an
  empty slot set, plus a **per-intent JSON schema** (anyOf, one branch per intent with only
  its D1 slots), so a disallowed slot cannot be decoded. The illustrations in the v3 rules
  are neutral ("new york city", "rock"), not taken from the dev clips.
- 19:55 results/NEXT_STEPS.md written (handover file: done / running + resume commands / left A-D / decisions). Updated after every step from now on.

## 2026-09-26 20:20, A1 done: Tier B prompt developed on SLURP dev and FROZEN (v3)
60 SLURP dev clips (router population, seed 42), ASR transcripts as input; both models; Ollama 0.34.4,
temperature 0, seed 42. `results/tierb/prompt_dev.csv`, caches `cache/tierb_dev/`:

| Model | Prompt | Correct plan | Intent correct | PLAN | REFUSE | CLARIFY | Invalid |
|---|---|---|---|---|---|---|---|
| 3B | v1 | 0.0167 | 0.2000 | 0.2500 | 0.1667 | 0.5333 | 0.0500 |
| 3B | v2 | 0.0167 | 0.4167 | 0.7167 | 0.0333 | 0.0500 | 0.2000 |
| 3B | v3 | **0.0500** | 0.5167 | 0.9667 | 0.0167 | 0.0167 | 0.0000 |
| 7B | v1 | 0.0000 | 0.0833 | 0.0833 | **0.5000** | 0.4167 | 0.0000 |
| 7B | v2 | 0.1333 | 0.5667 | 0.8333 | 0.0333 | 0.0167 | 0.1167 |
| 7B | v3 | **0.1500** | 0.5333 | 0.9667 | 0.0167 | 0.0167 | 0.0000 |

- **Finding: prompt v1 over-refused in-scope commands** (7B: 50% REFUSE + 42% CLARIFY; 3B: 53% CLARIFY).
- v3 is best on the correct-plan rate for both models and is **frozen**: `PROMPT_VERSION["slurp"] = "v3"` in
  `scripts/tierb.py`. `domains/slurp/tierb_prompt.json` holds prompt + schema per condition with SHA-256
  (main: prompt 6e65eb180292..., schema a442b89fd321...; noclarify: a403d2112f63... / a92d56f8366e...;
  unconstrained = main prompt without a schema), plus the dev scores and the 10 worked examples. The test
  sample was not touched before freezing.
- **3B vs 7B on dev:** the 7B is better (15.0% vs 5.0% correct plans; intent 53% vs 52%). Both models are run
  on the lab PC, as Ashirbad decided.
- Context (same 60 dev clips): Tier A y_exec 0.2500 (intent 0.5500). 7B v3 vs Tier A: both right 4, only
  Tier B right 5 (possible recoveries), only Tier A right 11. The two tiers are complementary, so escalation
  can only pay off if the router chooses well (E4).
- Dev n = 60, so the differences between versions are indicative (e.g. 9/60 vs 3/60 correct).
- 20:20 E5a resumed (Ollama unloaded).

## 2026-09-26 20:20-20:35, A4/A5: lab kit built (`lab_kit/`, 6.2 GB)
- Tier B test sample (`tierb.py sample slurp --router R2 --n 600`, seed 42): 600 clips, 60 per decile of
  R2's raw score over the SLURP test router population; Tier A y_exec in the sample 0.3533 (population
  0.3707). The first 200 ids are the ablation clips. -> `data/manifests/tierb_sample_slurp.json`.
- `scripts/build_lab_kit.py` -> `lab_kit/`: `aria/tier_b_local.py` (+ intents.py), `frozen/` (prompt +
  full plan schema for main and noclarify; checked against the SHA-256 frozen in
  `domains/slurp/tierb_prompt.json`), `inputs/` (text only: id, ASR transcript, gold text/intent/slots;
  600 + 200), `ollama_models/` (exactly the manifest-listed blobs of both Qwen tags: 3B 1.80 GiB +
  7B 4.36 GiB + small layers), `kit_manifest.json` (6 jobs = 2 models x main 600 / noclarify 200 /
  unconstrained 200 = 2,000 calls; model digests; file SHA-256; Ollama 0.34.4), `README_LAB.txt`
  (standalone Ollama zip v0.34.4, verified URL, 1,461,155,106 B; OLLAMA_MODELS pointed at the copied
  models; embeddable Python fallback; resume instructions), `run_lab.py` (standard library only:
  checks files/digests/version, writes env_lab.json and digests_lab.json, runs all jobs
  resumably, same cache format as `cache/tierb/`).
- Model digests (manifest SHA-256 = Ollama's /api/tags digest): 3B `357c53fb659c5076...`,
  7B `845dbda0ea48ed74...`.
- Smoke test on the laptop: `run_lab.py --check` -> all files OK, Ollama 0.34.4, both digests OK; the
  test output was deleted afterwards. A real-call smoke test (1-2 clips) is planned with A3, when the
  machine is quiet.
- `scripts/import_lab_results.py` (A5): checks model digests, the kit file hashes reported by the lab PC,
  and per job that the ids match exactly (no missing/extra/duplicates, right model/condition, no ERROR);
  only then copies into `cache/tierb/` (differing existing files backed up) and the lab metadata into
  `results/tierb/lab/`, and logs here.
- 2026-09-26 20:22 C4: E5b figure done (results/figures/E5b_feature_distributions.png + csv; palette validated with the dataviz validator: all checks pass, 3 slots < 3:1 contrast -> direct labels + distinct line styles + CSV table).

## 2026-09-26 20:17-21:26, B1-B4 run (alongside E5a) -> RESULTS_FOR_PAPER E1/E2 rebuilt from CSVs
- `train_router.py` re-run for slurp, slurp --crossfit, timers, timers --crossfit, stop (adds **R3nolp** = the same
  encoder without the log-p channel, 1,084 params asserted; saves per-seed test predictions to
  `cache/router_preds/`). R0-R3 numbers reproduce the previous run.
- **B1** `scripts/router_stats.py` -> `results/E1/stats.csv`: every CI and p-value from 1,000 paired resamples, unit =
  utterance (SLURP slurp_id: 2,937 clusters for 12,885 clips; STOP utt_key: 442 for 999; Timers identical normalised
  sentence: 229 for 235) and unit = clip (old). **Old vs new:** SLURP and STOP were *already* resampled by utterance in
  train_router since the first run (their old CIs equal the new ones); Timers was by clip. Utterance CIs are wider
  (SLURP R0 [0.7229, 0.7641] vs clip [0.7357, 0.7528]). Significance lost under utterance resampling: STOP
  intent->exec silent@20% (p 0.044 -> 0.150), STOP R0->R1 (0.116 -> 0.314, n.s. either way), SLURP R3nolp->R3
  (0.000 -> 0.022, still < 0.05). Everything else keeps its conclusion.
- **B3:** R3/R3nolp are reported as the mean of 5 seeds everywhere; in stats.csv each resample averages the metric over
  seeds. SLURP R3 0.8185 +- 0.0015 [0.8023, 0.8351]; STOP 0.8579 +- 0.0070; Timers 0.9743 +- 0.0086.
- **B2** R3nolp: SLURP 0.8161 (R3nolp->R3 +0.0024, p = 0.022); STOP 0.8598 (-0.0019, p = 0.648); Timers official
  0.9680; Timers CV 0.9511 vs R3 0.9527 (2/5 folds). **Finding: the CNN's gain comes from word timing, pauses and
  roles, not from the per-word confidence channel.**
- **B4** `scripts/timers_cv.py` (5 speaker-disjoint folds over all 2,151 Timers clips, 95 speakers; Tier A re-induced
  per fold; isotonic + tau inside the fold): R0 0.8929 +- 0.0125, R1 0.9241 +- 0.0233, R2 0.9223 +- 0.0222,
  R3 0.9527 +- 0.0091, R3nolp 0.9511 +- 0.0109; intent labels R1 0.8357 / R2 0.7883. Paired by fold: R0->R1 +0.0312
  (5/5), R1->R2 -0.0018 (1/5), R2->R3 +0.0304 (4/5), exec vs intent +0.0885 / +0.1341 (5/5).
  -> `results/E1/timers_cv.csv`, `timers_cv_summary.csv`.
- RESULTS_FOR_PAPER E1/E2 sections now come from `scripts/results_tables.py` (-> `results/E1/tables.md`), plus a C3
  table (lambda; global vs risk tau at c_sf 2/5/10). E5c: R3 removed (single-seed bundle); R1/R2 kept (C2).
  Surprises updated. Note: my splice first dropped the "Paper 2 reproduction" and "Recogniser cost" sections;
  both were restored from the logged numbers.
- 2026-09-26 21:29 C4: E1 ROC + reliability figures done for slurp/timers/stop (R3 and R3nolp averaged over 5 seeds: mean ROC on a common FPR grid, mean per-bin reliability) -> results/figures/E1_roc_reliability_*.png/.csv.

## 2026-09-26 22:11-22:40, E5a done; A3 done; lab kit smoke-tested -> kit READY
- **E5a ASR** finished 22:11: 4,436 resumed decodes in 1.91 h (+564 before the pause) = 5,000/5,000, 0 failed.
- **B3 for replayed R3:** only seed 42's R3 weights had been saved, so `scripts/save_r3_seeds.py slurp` refit seeds
  42-46 with the identical protocol and saved `domains/slurp/router_R3_s{42..46}.json/.pt`. **The seed-42 refit
  reproduces the saved model exactly** (max |score diff| = 0). E5a (and later E4/traces) average R3 over these 5.
- **E5a eval** (`scripts/e5_snr.py eval` -> `results/E5/snr.csv`; routers trained on clean speech, not retrained;
  clean-calibration isotonic and risk tau at c_sf = 5; R3 = mean of 5 seeds):

| Condition | WER | Tier A y_exec (routed) | AUC R0 / R1 / R2 / R3 | ECE R2 / R3 | Silent failure R2 / R3 | Escalation R2 |
|---|---|---|---|---|---|---|
| clean | 21.31% | 0.4039 | 0.7290 / 0.7346 / 0.7419 / 0.7947 | 0.0639 / 0.0659 | 0.0081 / 0.0035 | 0.9542 |
| SNR 20 dB | 23.65% | 0.3813 | 0.7232 / 0.7314 / 0.7416 / 0.7976 | 0.0490 / 0.0610 | 0.0081 / 0.0041 | 0.9594 |
| SNR 10 dB | 30.91% | 0.3534 | 0.7302 / 0.7594 / 0.7699 / 0.8222 | 0.0453 / 0.0529 | 0.0051 / 0.0031 | 0.9633 |
| SNR 5 dB | 35.55% | 0.3289 | 0.7335 / 0.7651 / 0.7766 / 0.8198 | 0.0383 / 0.0552 | 0.0061 / 0.0041 | 0.9654 |
| SNR 0 dB | 45.22% | 0.2888 | 0.7098 / 0.7490 / 0.7510 / 0.7962 | 0.0332 / 0.0459 | 0.0092 / 0.0024 | 0.9684 |
| reverb (real RIR) | 29.48% | 0.3547 | 0.7273 / 0.7413 / 0.7436 / 0.7896 | 0.0394 / 0.0550 | 0.0071 / 0.0037 | 0.9592 |

  **Finding: the acoustic features gain value as noise rises.** R0 -> R2 is +0.013 AUC clean, +0.040 at 10 dB,
  +0.043 at 5 dB, +0.041 at 0 dB. Calibration survives without retraining (ECE <= 0.066), and silent failures
  stay <= 0.9%.
- **C4 E5a figure** `results/figures/E5a_snr_curves.png/.csv` (reverb drawn as a separate marker, not joined to the
  SNR line; legend below the panels after two layout fixes).
- **A3: Tier B latency, frozen prompt v3, 20 SLURP DEV calls per model**, quiet laptop (no other job; AC, Best
  performance; fan profile Performance) -> `results/tierb/latency_dev_v3.csv`:

| Model | Mean s/call | p50 | p95 | Max | Warm-up (load + first prompt) | Prompt / output tokens | Answers |
|---|---|---|---|---|---|---|---|
| qwen2.5:3b-instruct | **4.814** | 4.779 | 5.405 | 5.548 | 57.1 s | 3,157 / 27.3 | 17 PLAN, 1 REFUSE, 2 CLARIFY |
| qwen2.5:7b-instruct | **6.922** | 6.697 | 8.975 | 9.591 | 122.1 s | 3,157 / 24.4 | 20 PLAN |

  Ashirbad's reading is confirmed: with the frozen prompt the 7B is ~44% slower per call than the 3B. The earlier
  5.5 s tie (prompt v1) came from the 7B mostly refusing. **These are the Tier B latencies for the paper;** the v1
  latency test is superseded. (The CPU-performance readings next to them, 63-86%, are taken ~2 s after the
  last call, when the CPU is already idling; they are not a throttling signal.)
- **Lab kit smoke test (real calls):** a throwaway copy of `lab_kit` with 2 clips per job (scratchpad) -> `run_lab.py`
  ran all 6 jobs (12 calls, both models, 7 min incl. model loads) and printed DONE. `import_lab_results.py --kit
  <smoke> --dry-run` passed. Against the real manifest it correctly refused (changed input hashes, 598/198 missing
  ids). Fix during the test: `--kit` option (scoping bug fixed). **The lab kit is ready.**

## 2026-09-27, plan D prepared while the lab results are pending
- `lab_kit/out_returned/` does not exist yet, so the Tier B test answers are still to come from the lab PC.
  Everything D needs was built and tested now, so that D is import -> one command -> figure.
- **`scripts/e4_replay.py`** (`score | replay | traces | all`):
  - Joins Tier A (features parquet) with the Tier B caches on the 600 sample ids (200 for the ablations).
  - Scores routers from the saved D2 bundles: R2, and R3 as 5 seed bundles.
  - Check first: on the 600 clips the bundles reproduce the E1 test predictions (`cache/router_preds`). R2 is
    identical; the R3 seeds agree within float32 precision (|raw| <= 2e-7, |s| <= 6e-5).
  - Outputs:
    - `results/tierb/test_scores.csv` and `test_per_clip.csv`: per model x condition, the correct-plan rate with
      an utterance-bootstrap CI, the intent rate, the PLAN/REFUSE/CLARIFY/INVALID rates, and Tier A vs Tier B
      complementarity.
    - `results/E4/cost_curve.csv`: global tau 0..1 in 0.05 steps; R2/R3 x 3B/7B; 600 main + 200 main /
      noclarify / unconstrained.
    - `results/E4/cost_grid_risk.csv`: the (tau_read, tau_write) grid on the 600.
    - `results/E4/summary.csv`: calibration-chosen operating points (c_sf 2/5/10, global vs risk tau) with CIs,
      plus the Tier A only / Tier B only / oracle references.
    - `results/E4/comparisons.csv`: paired bootstrap at c_sf = 5 for risk vs global, 7B vs 3B, R3 vs R2,
      system vs Tier A only, with vs without CLARIFY, and schema vs unconstrained.
    - `results/traces.json`.
  - Metrics per configuration:
    - system y_exec
    - wrong executions (a plan that runs and differs from gold: a Tier A silent failure or a wrong Tier B PLAN)
    - no-execution answers
    - escalation rate
    - recovered vs lost clips
    - mean latency = laptop ASR + parse + route + escalation x A3 Tier B mean (decision 20)
  - **Interpretation of "global vs risk tau" in E4:** the global threshold is swept as a curve. The risk scheme
    has two thresholds, so it is given as a full grid, and it is compared at the thresholds chosen on
    calibration (the fair comparison, since tau is never fitted on test).
  - **Traces rule** (fixed before seeing any Tier B test answer):
    - Configuration: R2 at the calibration risk tau (c_sf = 5) and the dev-chosen 7B.
    - Six categories in a fixed order, one seeded random clip each (seed 42), no clip reused:
      - Tier A success on a read-class command
      - Tier A success on a write-class command
      - CLARIFY
      - Tier B recovery
      - silent failure caught, intent right
      - silent failure caught, intent wrong
    - R2 was chosen because it is one bundle whose per-feature logit contributions can be shown; the 5-seed R3
      score is included in each record.
  - **Safety:** with missing Tier B answers the script refuses to write under `results/` (tested: it refused on
    the smoke output).
- **Tests:**
  - Real smoke output: 2 clips per job, run into the scratchpad.
  - A complete synthetic Tier B cache in the scratchpad (gold plans / CLARIFY / wrong plans in a fixed pattern)
    to exercise every code path. Invariants hold:
    - correct + wrong + no-execution = 1
    - recovered - lost = system - Tier A
    - tau = 0 reproduces Tier A alone
    - escalation is monotone in tau
    - the risk-grid diagonal equals the global curve
  - All synthetic files were deleted afterwards, and nothing was written to `results/`.
  - Note: at tau = 1, 0.7% of clips stay on Tier A because their calibrated s is exactly 1.0 (rule s >= tau).
- **Found while testing:** 14 of the 600 sample clips have a gold plan that repeats a slot type (e.g. two dates).
  Tier B's plan format (a slots dict) cannot express these, so Tier B cannot get them right. This is a property
  of the schema from D1; it will be stated with the E4 results.
- **Figure:** `scripts/make_figures_p3.py e4` -> `results/figures/E4_cost_curve.png/.csv`.
  - Three panels: system y_exec vs escalation rate, wrong executions vs escalation rate, y_exec vs mean latency.
  - Global-tau curves for R2/R3 x 3B/7B, with the calibration operating points marked.
  - It rendered correctly on the synthetic data (image discarded).

- 2026-09-29 correction: the heading "ASR pass complete (all 7 stages: 51,075 clips)" (2026-09-26 18:52) has an
  arithmetic slip. `cache/asr/*.jsonl` holds **45,075** clips (SLURP 31,265 + STOP 5,003 + Svarah 6,656 + Timers
  2,151; counted with wc -l). No result used the wrong total; NEXT_STEPS fixed.

## 2026-09-29, decision: conference paper = laptop ("mini") configuration; journal = fine-tuned version later
- **Ashirbad, after talking to his guide:**
  - Paper 3 (conference) is written from the current CPU-only laptop configuration: small.en, the rule-based
    Tier A, routers R0-R3 and the frozen prompt v3 with qwen2.5 3B/7B.
  - A later journal version will use university GPU resources for a fine-tuned full architecture (bigger or
    fine-tuned ASR, a fine-tuned Tier B, more router training data). That is separate work; nothing in Paper 3
    is re-tuned for it.
- The lab date is 6 October, so the Tier B test run moves to this laptop (Ashirbad, 29 Sep). This removes the
  "Tier B accuracy from a different machine" limitation: accuracy and latency now come from one machine.
- **Check before the run:** `scripts/tierb.py` builds exactly the frozen v3 prompts on this laptop.
  - prompt SHA-256 main/unconstrained 6e65eb18..., noclarify a403d211...: identical to
    `domains/slurp/tierb_prompt.json`
  - plan schemas (main, noclarify) identical to `lab_kit/frozen/`
  - Ollama 0.34.4; on AC, Best performance

## 2026-09-29 20:02-23:17, Tier B test run on the laptop, then E4 and traces
- **Run:** `bash scripts/run_tierb_laptop.sh` did 6 jobs in order (3B main 600 / noclarify 200 / unconstrained
  200, then 7B the same). 2,000 answers, 0 endpoint errors, every id present. 3 h 15 min.
- **Per-call time over the 999 calls after model load:**
  - 3B: 4.71 s mean (p95 5.77 s)
  - 7B: 6.78 s mean (p95 8.98 s)
  - This agrees with A3 (4.81 / 6.92 s).
- **Answer types:**
  - 3B main: 539 PLAN / 36 REFUSE / 25 CLARIFY
  - 7B main: 559 PLAN / 38 REFUSE / 3 CLARIFY
  - Invalid answers only without the schema: 10 (3B) and 12 (7B) of 200.
- **Commands:**
  - `scripts/e4_replay.py all` -> `tierb/test_scores.csv`, `test_per_clip.csv`, `E4/*.csv`, `traces.json`
  - `make_figures_p3.py e4` -> `figures/E4_cost_curve.png/.csv`
  - `results_e4_tables.py` -> `E4/tables.md`, pasted into RESULTS_FOR_PAPER
  - Column `lab_mean_latency_s_not_for_paper` renamed `mean_call_latency_s` (the run was on this laptop);
    `score` re-run, numbers unchanged.
- **Tier B on test (exact correct plan):**
  - 3B: 14.5% [11.8, 18.0]; 7B: 19.2% [15.9, 22.6]
  - Intent correct: 57.3% / 61.3%
  - Tier A on the same 600 clips: 35.3%
- **E4 finding: escalation to this Tier B lowers execution accuracy.**
  - At the calibration thresholds (c_sf = 5; 95-97% escalation), system y_exec is 16.3-20.9% vs 35.3% for Tier A
    alone (p < 0.001 for all four router x LLM).
  - Wrong executions rise to 72-74% (vs 64.7%).
  - On the global-tau curve, y_exec never exceeds Tier A alone.
  - Oracle 42.5% / 43.3%: Tier B recovers 7-8% of commands but loses 24-28%.
  - Cause: the tau rule (from the brief) is fitted on Tier A outcomes only and treats every escalation as safe.
  - Stated plainly in RESULTS (section E4, Limitations, Surprises). **Not changed:** a tau rule that uses Tier B's
    expected accuracy would need Tier B answers on the calibration split, which is a design change for Ashirbad
    to decide.
- **Other E4 results:**
  - 7B > 3B (+3.7 / +4.1 points, p = 0.026 / 0.006).
  - Risk vs global tau: n.s., except R3 + 3B, where risk is worse (p = 0.010).
  - R3 vs R2 at the system level: n.s. for y_exec.
  - CLARIFY is rare (4.2% / 0.5%); its ablation is n.s. for y_exec.
  - The schema removes invalid outputs but raises wrong executions by 4.5-5.5 points (p < 0.001).
- **Traces** (rule fixed on 27 Sep; R2 + 7B, risk tau):
  - audio-1492784702-headset and audio-1495733337 (Tier A successes)
  - audio--1504194231 (CLARIFY)
  - audio-1492783782 (Tier B recovery)
  - audio-1495732964 and audio-1488557062 (silent failures caught; the second one also wrong in Tier B)

## 2026-09-29 23:30, decision 23: E4 options 1 + 2 (Ashirbad)
- **Option 1:** report E4's negative result as it is (done above).
- **Option 2:** add a system-level tau rule, fitted on calibration only. Rule fixed before any calibration
  Tier B answer existed:
  - Router, score s and route rule unchanged (Tier A if s >= tau). Only the threshold choice changes.
  - Calibration sample: 600 clips of the SLURP calibration router population, equal counts per R2-score decile,
    seed 42 (`data/manifests/tierb_sample_slurp_calib.json`; 0 overlap with the test sample; Tier A y_exec
    in the sample 0.3117 vs population 0.3308).
  - Frozen Tier B (prompt v3, main condition), 3B and 7B, on those clips: `bash scripts/run_tierb_calib.sh`
    -> `cache/tierb/slurp_calib_<model>.jsonl`. Roughly 2 h; started 23:36.
  - tau = argmin of c_sf x wrong executions (by either tier) + c_fe x non-executions (CLARIFY/REFUSE/invalid).
    Correct = 0; c_sf = 5, c_fe = 1 (also c_sf 2, 10); grid 0..1 step 0.01; ties -> the lowest tau.
  - Chosen as one global tau and one per risk class, per LLM, for R2 and for each R3 seed.
  - Applied once to the existing 600 test answers: `scripts/e4_system_tau.py` ->
    `domains/slurp/system_tau.json` and `results/E4/system_tau_{calib,test,comparisons}.csv`.
    Nothing is fitted on test.
- **Code changes:**
  - `tierb.py`: `--split calib` for `sample` and `run`. The test sample file and cache names are unchanged, and
    a sample is never redrawn (the script refuses if the file exists).
  - `e4_replay.py`: the loader is split into `clip_table` / `score_routers` / `load_answers`. A re-run
    reproduces every E4 output byte for byte.
  - `make_figures_p3.py e4`: adds system-tau markers.
  - `results_e4_tables.py`: adds an E4b section.
  - All of this was tested on synthetic calibration answers in the scratchpad (deleted afterwards).

## 2026-09-29 23:36 - 2026-09-30 01:36, E4 option 2: system tau (decision 23)
- **Calibration Tier B run:** `bash scripts/run_tierb_calib.sh`, 600 calibration clips x 2 models, frozen v3 main
  condition. 1,200 answers, 0 errors.
  - 3B: 525 PLAN / 43 REFUSE / 32 CLARIFY
  - 7B: 561 PLAN / 35 REFUSE / 4 CLARIFY
  - Calibration exact-plan rates in `E4/system_tau_calib.csv` ("tier_b_only"): 3B 14.3%, 7B 23.5%. Tier A on
    the same clips: 31.2%.
- **Outputs:** `scripts/e4_system_tau.py` -> `domains/slurp/system_tau.json`, `results/E4/system_tau_calib.csv`,
  `system_tau_test.csv` and `system_tau_comparisons.csv`, applied once to the 600 test answers. Then
  `make_figures_p3.py e4` (system-tau markers; legend moved down so it no longer overlaps the axis labels) and
  `results_e4_tables.py` (E4b section) -> RESULTS_FOR_PAPER.
- **Chosen global system tau (c_sf = 5):** R2 0.20 (3B) / 0.13 (7B); R3 seed means 0.19 (3B) / 0.31 (7B).
  The brief's tau was 0.79 / 0.83.
- **Result on test:**
  - Against the brief's tau, all 8 configurations improve: y_exec +10.0 to +16.8 points and wrong executions
    -8.6 to -13.1 points (all p < 0.001); escalation 13-58% instead of 95-97%.
  - Against Tier A alone, the global system tau keeps y_exec level for R2 + 7B (35.5% vs 35.3%, p = 0.82;
    wrong -2.5 points, p = 0.002; 12.7% escalated; 2.68 s) and R3 + 3B (34.1%, p = 0.18; wrong -4.9 points,
    p < 0.001).
  - The per-risk-class system tau is worse than the global one on test (overfits the smaller read class).
- The traces keep the pre-registered configuration (R2 + 7B at the brief's risk tau); `traces.json` is unchanged.

## 2026-10-02, live demo, quick version (Ashirbad: test clips + microphone, quick version first, 7B)
- **Not an experiment.** Nothing is fitted and no result changes. It runs the frozen components on single
  commands.
- **`aria/pipeline_p3.py`:** one command through L1 -> L4, with every layer's output and timing:
  - Whisper small.en int8 (4 threads) -> speech gate -> Tier A parse + the 11 features -> R2 router -> Tier A
    plan or Tier B.
  - Tier B is built with `make_tierb` and checked at start-up against the frozen v3 prompt SHA-256 and schema
    SHA-256; it refuses to start if they differ.
  - Two switchable threshold rules:
    - system tau (E4b; R2 + 7B, global 0.13)
    - brief tau (E4; risk read 0.70 / write 0.90)
  - Whisper and spaCy are warmed up at start-up. Without it, the first parse took 7.7 s; afterwards about 1 ms.
- **`app/server.py`:**
  - Standard-library HTTP server, 127.0.0.1:8765 only, one command at a time (a lock, so Whisper and the LLM
    never run together). It warms the 7B at start.
  - Inputs: 24 SLURP test clips (the 6 paper traces, "turn off the alarm", and 17 seeded random clips from the
    Tier B sample; gold shown), or the browser microphone. Microphone audio is processed in memory and never
    written to disk.
- **`app/static/index.html`:**
  - Shows each layer: word confidences, token roles, feature contributions to the R2 logit, the s vs tau gauge,
    the plan, Tier A's unused plan, "ask Tier B anyway", the reply, a timing bar, and the verdict against gold
    (correct / right intent with wrong slots / wrong intent).
  - No external fonts or scripts, so it works offline. Palette from `docs/aria-architecture.html`.
  - Launcher: `run_demo.bat`. Preview config: `.claude/launch.json`.
- **Tested:**
  - "turn off the alarm" (far-field), system tau: s 0.43 >= 0.13 -> Tier A, wrong intent (lights off), 3.0 s.
  - Same clip, brief tau: s 0.43 < 0.90 -> Tier B 7B gives alarm_remove + an extra slot (right intent, not an
    exact match), 6.9 s.
  - Microphone endpoint with 16 kHz and 48 kHz WAV: same transcript and plan.
- **Note:** Ollama auto-updated to 0.35.0 after the experiments (which used 0.34.4). The 7B digest is unchanged
  (845dbda0ea48). This doesn't affect any result; the demo just runs on 0.35.0.
