# ARIA prototype

A runnable implementation of the design paper, built so each of the three
contributions can be **demonstrated and measured** rather than asserted.

```
python demos/demo1_acoustic_routing.py     # contribution 1
python demos/demo2_execution_objective.py  # contribution 2
python demos/demo3_dependency_order.py     # contribution 3
python tests/evaluate.py                    # the numbers for Paper 3
```

---

## Read this before quoting any number

The speech recognizer is **simulated** (`aria/asr_sim.py`). Nothing here
touches a microphone. The simulation fabricates confidence values with the
same shape Whisper reports, and corrupts transcripts using acoustically
plausible confusions ("finance" → "fine ants", "report" → "rapport").

That is enough to show the *mechanism* works end to end — the router
consumes real feature vectors, the calibration trains on real execution
outcomes, escalation really fires. It is **not** evidence about real
speech. Any paper section using these numbers has to say "simulated"
out loud. Claiming otherwise is the exact failure the paper criticises
Speech-RPA for.

Tier B is also a stub. It routes correctly and then does nothing, because
no LLM endpoint is configured.

---

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Optional, to rebuild from scratch:

```bash
python data/generate_dataset.py      # regenerate the 60-row dataset (seeded)
python tests/build_ground_truth.py   # recompute expected results
python aria/calibrate.py             # retrain the router
```

---

## The dataset

60 synthetic employees across 6 departments, in `data/employees.csv`.
Shaped deliberately:

- **Uneven department sizes** (Operations 14, Marketing 5) so a wrong
  filter produces an obviously wrong row count, not an ambiguous one
- **Numeric salary** rather than a band, so ranking and averaging have a
  real continuous variable
- **Join dates spread 2014–2025**, so date thresholds actually partition
- **Attendance and leave columns**, so more than one metric can be asked
  for and the system has to pick the right one

Regenerated deterministically from seed 42, so every number in the paper
can be reproduced from a clean checkout.

---

## Contribution 1 — routing on acoustic confidence

`demos/demo1_acoustic_routing.py`

Takes one command, runs it under three conditions. The words you say are
identical each time; what the recognizer hears, how confident it reports
itself, and where the router sends it are not.

A text-only router (FrugalGPT, RouteLLM) sees the same input in all three
rows and cannot behave differently. It has no access to the first three
features in our vector, because typed input carries no uncertainty.

Where it lives: `aria/asr_sim.py` (the signal), `aria/router.py`
(`FEATURE_ORDER` — three acoustic features, four lexical).

---

## Contribution 2 — the routing objective is execution success

`demos/demo2_execution_objective.py` and `aria/calibrate.py`

The router is a logistic regression with isotonic calibration, and the
label it trains on is **"did Tier A produce the correct rows"** — not
"did the reply read well". `aria/calibrate.py` builds that training set
by forcing every command down Tier A under every acoustic condition and
comparing the resulting table against ground truth computed independently
in `tests/build_ground_truth.py`.

The independence matters. If the expected values were produced by the
system under test, the evaluation would agree with itself no matter how
wrong it was.

`tests/evaluate.py` then reports **intent accuracy and execution accuracy
side by side**. The gap between them is the count of *silent failures*:
runs where the intents looked right, the system answered with a confident
sentence, and the table was wrong. A text-quality metric scores every one
of those as a pass.

It also reports **false escalations** — commands the router sent to Tier B
that Tier A would in fact have handled correctly. That's the cost side of
routing, and it's the metric that tells you whether the threshold is set
sensibly.

---

## Contribution 3 — dependency-ordered multi-intent execution

`demos/demo3_dependency_order.py`

Runs the same multi-intent command twice — once in the order the words
were spoken, once topologically sorted against the precedence relation.
Both report success. Only one produces the right table.

The interesting cases are the ones where speaking order and execution
order disagree: *"generate a report for marketing after you filter them"*
mentions the report first, but building it first produces a document
describing all 60 employees. *"export it and filter sales"* run in spoken
order exports every record in the company.

Where it lives: `aria/intents.py` (the precedence relation, Table II),
`aria/executor.py` (`order_intents`, Algorithm 2).

---

## Interactive use

```bash
python cli.py                       # typed, no acoustic signal
python cli.py --condition noisy     # with simulated recognizer noise
```

Inside: `:clean` `:noisy` `:very_noisy` `:typed` switch condition,
`:spoken` `:dependency` switch ordering, `:state` shows settings.

Try the same command under `:clean` then `:very_noisy` and watch the tier
change. Try a multi-intent command under `:spoken` then `:dependency` and
watch the row counts change.

---

## File map

| File | Role in the paper |
|---|---|
| `aria/intents.py` | Ten-intent inventory and precedence relation (Table II) |
| `aria/nlp_engine.py` | Tier A parsing — lemma matching, slot extraction |
| `aria/asr_sim.py` | Simulated recognizer: confidence + transcript corruption |
| `aria/router.py` | Routing policy (Algorithm 1), acoustic + lexical features |
| `aria/calibrate.py` | Trains the router on execution outcomes |
| `aria/executor.py` | Dependency-ordered execution (Algorithm 2) |
| `aria/handlers.py` | Role-based task executor over the HR table |
| `aria/scoring.py` | Execution-outcome checking |
| `aria/tier_b.py` | Escalation path — stubbed, pluggable |
| `tests/build_ground_truth.py` | Expected results, computed independently |
| `tests/evaluate.py` | Dual metrics, silent failures, false escalations |

---

## What would strengthen this most, in order

1. **Real ASR.** Swap `asr_sim` for Whisper. The feature vector and
   calibration are already built for it — it is a change of source, not
   of design. This is the single change that turns simulated results into
   real ones.
2. **A real Tier B.** Wire a schema-constrained LLM call into
   `aria/tier_b.py` and measure what escalation actually buys.
3. **More commands, and splits that resist leakage.** Family-level and
   speaker-level splits only become meaningful once there are several
   phrasings per intent and more than one speaker.
4. **Real HR data** if your guide wants results tied to actual records.
