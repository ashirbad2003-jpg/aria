### E1: does acoustic evidence predict execution failure, and does alignment help?

Sources: `E1/stats.csv` (all CIs and p-values: 1,000 bootstrap resamples of whole utterances,
the same resamples for every model, so comparisons are paired), `E1/metrics.csv` (Brier, ECE),
`E1/timers_cv_summary.csv`. R3 and R3nolp are the **mean over 5 seeds** (the seed std is shown); inside
every bootstrap resample the metric is averaged over the seeds, so no single seed is reported.
Population = test clips that pass the speech gate and that Tier A parsed. AUC is on the raw score;
Brier/ECE are on the isotonic-calibrated score. Silent failure @ risk tau = share of test clips
routed to Tier A that fail, with per-risk-class thresholds from calibration (c_sf = 5).

**SLURP test (seen speakers)**: 12885 clips, 2937 utterances.

| Model | Features | AUC [95% CI] | Brier | ECE | Silent failure @ risk tau [95% CI] | Silent failures @ 20% escalation |
|---|---|---|---|---|---|---|
| R0 | lexical (5) | 0.7442 [0.7229, 0.7641] | 0.1912 | 0.0308 | 0.0028 [0.0014, 0.0044] | 0.4581 |
| R1 | + global acoustic (8) | 0.7554 [0.7357, 0.7744] | 0.1885 | 0.0267 | 0.0097 [0.0066, 0.0139] | 0.4542 |
| R2 | + aligned acoustic (11) | 0.7645 [0.7450, 0.7826] | 0.1855 | 0.0264 | 0.0085 [0.0048, 0.0136] | 0.4525 |
| R3 | + 1D-CNN over words (1,132 params) | 0.8185 +- 0.0015 [0.8023, 0.8351] | 0.1645 | 0.0311 | 0.0051 [0.0031, 0.0075] | 0.4450 |
| R3nolp | R3 without the log-p channel (1,084 params) | 0.8161 +- 0.0010 [0.7994, 0.8324] | 0.1652 | 0.0290 | 0.0056 [0.0037, 0.0082] | 0.4456 |

| Comparison | dAUC [95% CI] | p (AUC) | d silent @ 20% esc | p |
|---|---|---|---|---|
| R0 -> R1 | +0.0112 [+0.0064, +0.0165] | 0.000 | -0.0047 | 0.000 |
| R1 -> R2 | +0.0092 [+0.0055, +0.0128] | 0.000 | -0.0014 | 0.202 |
| R2 -> R3 | +0.0537 [+0.0441, +0.0628] | 0.000 | -0.0077 | 0.000 |
| R2 -> R3nolp | +0.0513 [+0.0418, +0.0607] | 0.000 | -0.0071 | 0.000 |
| R3nolp -> R3 | +0.0024 [+0.0004, +0.0044] | 0.022 | -0.0006 | 0.326 |

**Timers and Such test (official split, unseen speakers)**: 235 clips, 229 utterances.

| Model | Features | AUC [95% CI] | Brier | ECE | Silent failure @ risk tau [95% CI] | Silent failures @ 20% escalation |
|---|---|---|---|---|---|---|
| R0 | lexical (5) | 0.9276 [0.8422, 0.9915] | 0.0269 | 0.0060 | 0.0213 [0.0043, 0.0388] | 0.0128 |
| R1 | + global acoustic (8) | 0.9716 [0.9357, 0.9974] | 0.0326 | 0.0237 | 0.0213 [0.0043, 0.0422] | 0.0085 |
| R2 | + aligned acoustic (11) | 0.9763 [0.9461, 0.9970] | 0.0299 | 0.0185 | 0.0213 [0.0043, 0.0422] | 0.0085 |
| R3 | + 1D-CNN over words (1,132 params) | 0.9743 +- 0.0086 [0.9419, 0.9972] | 0.0285 | 0.0198 | 0.0162 [0.0034, 0.0315] | 0.0060 |
| R3nolp | R3 without the log-p channel (1,084 params) | 0.9680 +- 0.0073 [0.9187, 0.9989] | 0.0195 | 0.0140 | 0.0145 [0.0017, 0.0299] | 0.0085 |

| Comparison | dAUC [95% CI] | p (AUC) | d silent @ 20% esc | p |
|---|---|---|---|---|
| R0 -> R1 | +0.0445 [-0.0095, +0.1177] | 0.242 | -0.0061 | 0.560 |
| R1 -> R2 | +0.0047 [-0.0010, +0.0130] | 0.194 | -0.0009 | 1.000 |
| R2 -> R3 | -0.0014 [-0.0312, +0.0281] | 0.950 | -0.0017 | 0.848 |
| R2 -> R3nolp | -0.0077 [-0.0449, +0.0172] | 0.786 | +0.0013 | 0.902 |
| R3nolp -> R3 | +0.0062 [-0.0117, +0.0298] | 0.594 | -0.0030 | 0.628 |

**STOP held-out 20% (within-test split)**: 999 clips, 442 utterances.

| Model | Features | AUC [95% CI] | Brier | ECE | Silent failure @ risk tau [95% CI] | Silent failures @ 20% escalation |
|---|---|---|---|---|---|---|
| R0 | lexical (5) | 0.7443 [0.6818, 0.8037] | 0.1580 | 0.0687 | 0.0040 [0.0000, 0.0103] | 0.5636 |
| R1 | + global acoustic (8) | 0.7356 [0.6690, 0.7976] | 0.1688 | 0.0724 | 0.0030 [0.0000, 0.0083] | 0.5636 |
| R2 | + aligned acoustic (11) | 0.7853 [0.7231, 0.8385] | 0.1575 | 0.0815 | 0.0150 [0.0063, 0.0252] | 0.5646 |
| R3 | + 1D-CNN over words (1,132 params) | 0.8579 +- 0.0070 [0.8072, 0.8977] | 0.1253 | 0.0428 | 0.0172 [0.0055, 0.0336] | 0.5606 |
| R3nolp | R3 without the log-p channel (1,084 params) | 0.8598 +- 0.0080 [0.8066, 0.9007] | 0.1243 | 0.0401 | 0.0228 [0.0062, 0.0523] | 0.5604 |

| Comparison | dAUC [95% CI] | p (AUC) | d silent @ 20% esc | p |
|---|---|---|---|---|
| R0 -> R1 | -0.0084 [-0.0256, +0.0069] | 0.314 | +0.0003 | 1.000 |
| R1 -> R2 | +0.0494 [+0.0195, +0.0803] | 0.002 | +0.0012 | 0.828 |
| R2 -> R3 | +0.0723 [+0.0372, +0.1137] | 0.000 | -0.0046 | 0.240 |
| R2 -> R3nolp | +0.0742 [+0.0388, +0.1161] | 0.000 | -0.0049 | 0.226 |
| R3nolp -> R3 | -0.0019 [-0.0098, +0.0063] | 0.648 | +0.0003 | 0.790 |

**Timers and Such, speaker-disjoint 5-fold CV** over all 2,151 real clips (95 speakers; per fold, Tier A
re-induced from the training speakers' text, router fit / isotonic + tau on a speaker split of the
training folds). Mean +- std over folds; R3/R3nolp are also averaged over 5 seeds per fold.

| Model | AUC | Brier | ECE | Silent failures @ 20% esc |
|---|---|---|---|---|
| R0 | 0.8929 +- 0.0125 | 0.0327 | 0.0094 | 0.0282 |
| R1 | 0.9241 +- 0.0233 | 0.0347 | 0.0150 | 0.0212 |
| R2 | 0.9223 +- 0.0222 | 0.0333 | 0.0160 | 0.0208 |
| R3 | 0.9527 +- 0.0091 | 0.0340 | 0.0219 | 0.0139 |
| R3nolp | 0.9511 +- 0.0109 | 0.0289 | 0.0183 | 0.0160 |
| R1_intentlabel | 0.8357 +- 0.0185 | 0.1182 | 0.1207 | 0.0334 |
| R2_intentlabel | 0.7883 +- 0.0245 | 0.1196 | 0.1205 | 0.0457 |

| Comparison (paired by fold) | mean dAUC +- std | folds where the second model is better |
|---|---|---|
| R0 -> R1 | +0.0312 +- 0.0184 | 5/5 |
| R1 -> R2 | -0.0018 +- 0.0035 | 1/5 |
| R2 -> R3 | +0.0304 +- 0.0230 | 4/5 |
| R2 -> R3nolp | +0.0287 +- 0.0232 | 4/5 |
| R3nolp -> R3 | +0.0017 +- 0.0053 | 2/5 |
| R1_intentlabel -> R1 | +0.0885 +- 0.0321 | 5/5 |
| R2_intentlabel -> R2 | +0.1341 +- 0.0161 | 5/5 |

### E2: execution labels vs intent labels

Both label choices are scored against y_exec. The intent-trained system is also calibrated and thresholded on
y_intent (it believes intent-correct = success). Source: `E1/stats.csv` (pairs), `E1/metrics.csv`, `E2/gap.csv`.

| Corpus | Model | AUC, trained on y_intent | AUC, trained on y_exec | dAUC [95% CI] | p | ECE intent / exec | Silent failure @ tau, intent / exec |
|---|---|---|---|---|---|---|---|
| slurp | R1 | 0.7313 | 0.7554 | +0.0240 [+0.0170, +0.0317] | 0.000 | 0.2029 / 0.0267 | 0.0227 / 0.0097 |
| slurp | R2 | 0.7389 | 0.7645 | +0.0256 [+0.0179, +0.0336] | 0.000 | 0.2012 / 0.0264 | 0.0335 / 0.0085 |
| timers | R1 | 0.8195 | 0.9716 | +0.1534 [+0.0346, +0.2804] | 0.004 | 0.1021 / 0.0237 | 0.1021 / 0.0213 |
| timers | R2 | 0.8189 | 0.9763 | +0.1571 [+0.0548, +0.2733] | 0.000 | 0.1021 / 0.0185 | 0.1021 / 0.0213 |
| stop | R1 | 0.6387 | 0.7356 | +0.0985 [+0.0430, +0.1585] | 0.002 | 0.3721 / 0.0724 | 0.1431 / 0.0030 |
| stop | R2 | 0.6753 | 0.7853 | +0.1111 [+0.0560, +0.1700] | 0.000 | 0.3701 / 0.0815 | 0.1512 / 0.0150 |

Paper 2 gap on real speech (Tier A on all test clips of the corpus):

| Corpus | Test clips | Tier A intent accuracy | Tier A y_exec | Right intent but wrong execution |
|---|---|---|---|---|
| slurp | 13078 | 0.5989 | 0.3652 | 0.2337 |
| timers | 240 | 0.9750 | 0.8792 | 0.0958 |
| stop | 999 | 0.6476 | 0.2452 | 0.4024 |
