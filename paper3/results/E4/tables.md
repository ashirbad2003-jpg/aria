### Tier B on SLURP test (frozen prompt v3, this laptop)

Source: `tierb/test_scores.csv`, `tierb/test_per_clip.csv`. 600 test clips (router population, equal counts per
R2-score decile, seed 42); the ablations use the first 200 of them. Input = the ASR transcript. Correct plan =
intent and slot multiset equal gold after normalisation (the Tier A rule). REFUSE / CLARIFY / invalid = not
executed. CI: 1,000 bootstrap resamples of utterances.

| LLM | Condition | Clips | Correct plan [95% CI] | Intent correct | PLAN | REFUSE | CLARIFY | Invalid | Tier A y_exec, same clips | Only B right / only A right / both |
|---|---|---|---|---|---|---|---|---|---|---|
| 3B | main | 600 | 14.5% [11.8, 18.0] | 57.3% | 89.8% | 6.0% | 4.2% | 0.0% | 35.3% | 43 / 168 / 44 |
| 3B | main | 200 | 17.5% [12.4, 23.0] | 58.0% | 91.5% | 7.0% | 1.5% | 0.0% | 37.0% | 16 / 55 / 19 |
| 3B | noclarify | 200 | 19.0% [13.6, 25.0] | 60.0% | 95.0% | 5.0% | 0.0% | 0.0% | 37.0% | 17 / 53 / 21 |
| 3B | unconstrained | 200 | 17.0% [12.0, 22.8] | 56.0% | 86.5% | 7.0% | 1.5% | 5.0% | 37.0% | 16 / 56 / 18 |
| 7B | main | 600 | 19.2% [15.9, 22.6] | 61.3% | 93.2% | 6.3% | 0.5% | 0.0% | 35.3% | 48 / 145 / 67 |
| 7B | main | 200 | 23.5% [17.4, 30.1] | 63.0% | 93.0% | 6.5% | 0.5% | 0.0% | 37.0% | 20 / 47 / 27 |
| 7B | noclarify | 200 | 25.0% [18.7, 31.7] | 63.5% | 93.5% | 6.5% | 0.0% | 0.0% | 37.0% | 20 / 44 / 30 |
| 7B | unconstrained | 200 | 23.0% [16.8, 29.8] | 60.5% | 87.0% | 6.5% | 0.5% | 6.0% | 37.0% | 19 / 47 / 27 |

### E4: what escalation buys (replay on the 600-clip Tier B sample)

Sources: `E4/summary.csv`, `E4/comparisons.csv`, `E4/cost_curve.csv`, `E4/cost_grid_risk.csv`, figure
`figures/E4_cost_curve.png`. Route: Tier A if s >= tau(plan), else Tier B. Thresholds are the ones chosen on the
calibration split (c_sf = 5, c_fe = 1), never on test. System y_exec = the executed plan equals gold. Wrong
execution = a plan runs and differs from gold (Tier A silent failure or a wrong Tier B PLAN). No execution =
Tier B answered CLARIFY / REFUSE / invalid. Mean latency = ASR 1.80 s + parse 1.7 ms + route + escalation rate
x Tier B mean call (3B: 4.81 s, 7B: 6.92 s; laptop, A3). R3 = mean of 5 seeds.

| Router | LLM | Thresholds | Escalation | System y_exec [95% CI] | Wrong executions [95% CI] | No execution | Recovered by B | Lost by B | Mean latency |
|---|---|---|---|---|---|---|---|---|---|
| – | 3B | Tier A only (never escalate) | 0.0% | 35.3% [31.2, 39.2] | 64.7% [60.8, 68.8] | 0.0% | – | – | 1.80 s |
| – | 3B | Tier B only (always escalate) | 100.0% | 14.5% [11.8, 18.0] | 75.3% [71.6, 79.0] | 10.2% | – | – | 6.62 s |
| R2 | 3B | global tau 0.79 | 96.8% | 16.5% [13.5, 20.1] | 73.3% [69.6, 77.0] | 10.2% | 6.8% | 25.7% | 6.46 s |
| R2 | 3B | risk tau 0.70 / 0.90 | 95.7% | 16.3% [13.4, 19.9] | 73.8% [70.2, 77.5] | 9.8% | 6.7% | 25.7% | 6.41 s |
| R3 | 3B | global tau 0.83 | 94.5% | 17.8% [14.8, 21.3] | 72.2% [68.6, 75.7] | 10.0% | 6.7% | 24.2% | 6.35 s |
| R3 | 3B | risk tau 0.80 / 0.91 | 95.5% | 16.5% [13.8, 20.0] | 73.6% [69.9, 77.2] | 9.9% | 6.8% | 25.6% | 6.40 s |
| – | 7B | Tier A only (never escalate) | 0.0% | 35.3% [31.2, 39.2] | 64.7% [60.8, 68.8] | 0.0% | – | – | 1.80 s |
| – | 7B | Tier B only (always escalate) | 100.0% | 19.2% [15.9, 22.6] | 74.0% [70.2, 77.7] | 6.8% | – | – | 8.73 s |
| R2 | 7B | global tau 0.79 | 96.8% | 19.7% [16.4, 23.0] | 73.7% [69.7, 77.5] | 6.7% | 7.5% | 23.2% | 8.51 s |
| R2 | 7B | risk tau 0.70 / 0.90 | 95.7% | 20.0% [16.6, 23.4] | 73.5% [69.7, 77.4] | 6.5% | 7.5% | 22.8% | 8.43 s |
| R3 | 7B | global tau 0.83 | 94.5% | 20.9% [17.7, 24.2] | 72.3% [68.4, 76.0] | 6.8% | 7.5% | 21.9% | 8.35 s |
| R3 | 7B | risk tau 0.80 / 0.91 | 95.5% | 20.6% [17.3, 24.0] | 72.6% [68.5, 76.1] | 6.8% | 7.6% | 22.3% | 8.42 s |

Upper bound (either tier right, not a policy): 3B 42.5% [38.2, 46.6], 7B 43.3% [39.1, 47.4].

Cost sensitivity (calibration thresholds for c_sf = 2 / 5 / 10; 600 clips, main condition):

| Router | LLM | Thresholds | c_sf | Escalation | System y_exec | Wrong executions | Mean latency |
|---|---|---|---|---|---|---|---|
| R2 | 3B | global | 2 | 87.5% | 21.5% | 69.3% | 6.02 s |
| R2 | 3B | global | 5 | 96.8% | 16.5% | 73.3% | 6.46 s |
| R2 | 3B | global | 10 | 100.0% | 14.5% | 75.3% | 6.62 s |
| R2 | 3B | risk | 2 | 86.3% | 22.2% | 68.7% | 5.96 s |
| R2 | 3B | risk | 5 | 95.7% | 16.3% | 73.8% | 6.41 s |
| R2 | 3B | risk | 10 | 98.7% | 15.3% | 74.5% | 6.55 s |
| R2 | 7B | global | 2 | 87.5% | 23.3% | 70.5% | 7.86 s |
| R2 | 7B | global | 5 | 96.8% | 19.7% | 73.7% | 8.51 s |
| R2 | 7B | global | 10 | 100.0% | 19.2% | 74.0% | 8.73 s |
| R2 | 7B | risk | 2 | 86.3% | 23.7% | 70.2% | 7.78 s |
| R2 | 7B | risk | 5 | 95.7% | 20.0% | 73.5% | 8.43 s |
| R2 | 7B | risk | 10 | 98.7% | 19.3% | 74.0% | 8.63 s |
| R3 | 3B | global | 2 | 83.0% | 24.3% | 66.4% | 5.80 s |
| R3 | 3B | global | 5 | 94.5% | 17.8% | 72.2% | 6.35 s |
| R3 | 3B | global | 10 | 98.5% | 15.0% | 74.9% | 6.55 s |
| R3 | 3B | risk | 2 | 81.6% | 25.8% | 65.1% | 5.73 s |
| R3 | 3B | risk | 5 | 95.5% | 16.5% | 73.6% | 6.40 s |
| R3 | 3B | risk | 10 | 96.5% | 16.1% | 73.9% | 6.45 s |
| R3 | 7B | global | 2 | 83.0% | 25.8% | 68.0% | 7.55 s |
| R3 | 7B | global | 5 | 94.5% | 20.9% | 72.3% | 8.35 s |
| R3 | 7B | global | 10 | 98.5% | 18.9% | 74.3% | 8.62 s |
| R3 | 7B | risk | 2 | 81.6% | 27.0% | 66.7% | 7.45 s |
| R3 | 7B | risk | 5 | 95.5% | 20.6% | 72.6% | 8.42 s |
| R3 | 7B | risk | 10 | 96.5% | 20.1% | 73.0% | 8.48 s |

Ablations on the 200 ablation clips (risk tau, c_sf = 5):

| Router | LLM | Tier B condition | Escalation | System y_exec | Wrong executions | No execution |
|---|---|---|---|---|---|---|
| R2 | 3B | main | 93.5% | 21.5% | 70.5% | 8.0% |
| R2 | 3B | noclarify | 93.5% | 21.5% | 73.5% | 5.0% |
| R2 | 3B | unconstrained | 93.5% | 21.0% | 66.0% | 13.0% |
| R2 | 7B | main | 93.5% | 25.0% | 68.0% | 7.0% |
| R2 | 7B | noclarify | 93.5% | 26.5% | 67.0% | 6.5% |
| R2 | 7B | unconstrained | 93.5% | 24.5% | 62.5% | 13.0% |
| R3 | 3B | main | 93.2% | 21.3% | 70.6% | 8.1% |
| R3 | 3B | noclarify | 93.2% | 21.6% | 73.4% | 5.0% |
| R3 | 3B | unconstrained | 93.2% | 20.8% | 66.1% | 13.1% |
| R3 | 7B | main | 93.2% | 25.6% | 67.4% | 7.0% |
| R3 | 7B | noclarify | 93.2% | 26.9% | 66.6% | 6.5% |
| R3 | 7B | unconstrained | 93.2% | 25.1% | 61.9% | 13.0% |

Paired comparisons (same bootstrap resamples of utterances; c_sf = 5; delta = a - b, in percentage points):

| Comparison | Clips | a | b | Metric | a | b | Delta [95% CI] | p |
|---|---|---|---|---|---|---|---|---|
| risk vs global tau | 600 | R2+3B risk | R2+3B global | sys_exec | 16.3% | 16.5% | -0.2 [-1.7, +1.4] | 0.906 |
| risk vs global tau | 600 | R2+3B risk | R2+3B global | wrong_exec | 73.8% | 73.3% | +0.5 [-1.0, +2.0] | 0.566 |
| risk vs global tau | 600 | R2+3B risk | R2+3B global | escalated | 95.7% | 96.8% | -1.2 [-2.8, +0.5] | 0.192 |
| system vs Tier A only | 600 | R2+3B risk | Tier A only | sys_exec | 16.3% | 35.3% | -19.0 [-23.4, -14.4] | 0.000 |
| system vs Tier A only | 600 | R2+3B risk | Tier A only | wrong_exec | 73.8% | 64.7% | +9.2 [+4.1, +14.4] | 0.000 |
| system vs Tier A only | 600 | R2+3B risk | Tier A only | escalated | 95.7% | 0.0% | +95.7 [+93.8, +97.5] | 0.000 |
| risk vs global tau | 600 | R2+7B risk | R2+7B global | sys_exec | 20.0% | 19.7% | +0.3 [-0.7, +1.3] | 0.614 |
| risk vs global tau | 600 | R2+7B risk | R2+7B global | wrong_exec | 73.5% | 73.7% | -0.2 [-1.2, +0.9] | 0.914 |
| risk vs global tau | 600 | R2+7B risk | R2+7B global | escalated | 95.7% | 96.8% | -1.2 [-2.8, +0.5] | 0.192 |
| system vs Tier A only | 600 | R2+7B risk | Tier A only | sys_exec | 20.0% | 35.3% | -15.3 [-19.6, -10.7] | 0.000 |
| system vs Tier A only | 600 | R2+7B risk | Tier A only | wrong_exec | 73.5% | 64.7% | +8.8 [+3.5, +13.5] | 0.000 |
| system vs Tier A only | 600 | R2+7B risk | Tier A only | escalated | 95.7% | 0.0% | +95.7 [+93.8, +97.5] | 0.000 |
| 7B vs 3B | 600 | R2+7B risk | R2+3B risk | sys_exec | 20.0% | 16.3% | +3.7 [+0.5, +6.7] | 0.026 |
| 7B vs 3B | 600 | R2+7B risk | R2+3B risk | wrong_exec | 73.5% | 73.8% | -0.3 [-4.2, +3.5] | 0.866 |
| 7B vs 3B | 600 | R2+7B risk | R2+3B risk | escalated | 95.7% | 95.7% | +0.0 [+0.0, +0.0] | 1.000 |
| risk vs global tau | 600 | R3+3B risk | R3+3B global | sys_exec | 16.5% | 17.8% | -1.3 [-2.3, -0.3] | 0.010 |
| risk vs global tau | 600 | R3+3B risk | R3+3B global | wrong_exec | 73.6% | 72.2% | +1.4 [+0.4, +2.5] | 0.008 |
| risk vs global tau | 600 | R3+3B risk | R3+3B global | escalated | 95.5% | 94.5% | +1.0 [-0.1, +2.2] | 0.066 |
| system vs Tier A only | 600 | R3+3B risk | Tier A only | sys_exec | 16.5% | 35.3% | -18.8 [-23.3, -14.2] | 0.000 |
| system vs Tier A only | 600 | R3+3B risk | Tier A only | wrong_exec | 73.6% | 64.7% | +8.9 [+3.8, +14.0] | 0.000 |
| system vs Tier A only | 600 | R3+3B risk | Tier A only | escalated | 95.5% | 0.0% | +95.5 [+93.7, +97.1] | 0.000 |
| risk vs global tau | 600 | R3+7B risk | R3+7B global | sys_exec | 20.6% | 20.9% | -0.3 [-1.2, +0.5] | 0.458 |
| risk vs global tau | 600 | R3+7B risk | R3+7B global | wrong_exec | 72.6% | 72.3% | +0.3 [-0.6, +1.2] | 0.518 |
| risk vs global tau | 600 | R3+7B risk | R3+7B global | escalated | 95.5% | 94.5% | +1.0 [-0.1, +2.2] | 0.066 |
| system vs Tier A only | 600 | R3+7B risk | Tier A only | sys_exec | 20.6% | 35.3% | -14.7 [-18.9, -10.1] | 0.000 |
| system vs Tier A only | 600 | R3+7B risk | Tier A only | wrong_exec | 72.6% | 64.7% | +7.9 [+2.4, +12.4] | 0.000 |
| system vs Tier A only | 600 | R3+7B risk | Tier A only | escalated | 95.5% | 0.0% | +95.5 [+93.7, +97.1] | 0.000 |
| 7B vs 3B | 600 | R3+7B risk | R3+3B risk | sys_exec | 20.6% | 16.5% | +4.1 [+0.8, +7.2] | 0.006 |
| 7B vs 3B | 600 | R3+7B risk | R3+3B risk | wrong_exec | 72.6% | 73.6% | -1.0 [-5.1, +2.8] | 0.590 |
| 7B vs 3B | 600 | R3+7B risk | R3+3B risk | escalated | 95.5% | 95.5% | +0.0 [+0.0, +0.0] | 1.000 |
| R3 vs R2 | 600 | R3+3B risk | R2+3B risk | sys_exec | 16.5% | 16.3% | +0.2 [-0.9, +1.3] | 0.700 |
| R3 vs R2 | 600 | R3+3B risk | R2+3B risk | wrong_exec | 73.6% | 73.8% | -0.3 [-1.4, +1.0] | 0.654 |
| R3 vs R2 | 600 | R3+3B risk | R2+3B risk | escalated | 95.5% | 95.7% | -0.1 [-1.4, +1.2] | 0.838 |
| R3 vs R2 | 600 | R3+7B risk | R2+7B risk | sys_exec | 20.6% | 20.0% | +0.6 [-0.2, +1.4] | 0.134 |
| R3 vs R2 | 600 | R3+7B risk | R2+7B risk | wrong_exec | 72.6% | 73.5% | -0.9 [-1.9, -0.0] | 0.048 |
| R3 vs R2 | 600 | R3+7B risk | R2+7B risk | escalated | 95.5% | 95.7% | -0.1 [-1.4, +1.2] | 0.838 |
| with vs without CLARIFY | 200 | R2+3B main | R2+3B noclarify | sys_exec | 21.5% | 21.5% | +0.0 [-2.0, +2.0] | 1.000 |
| with vs without CLARIFY | 200 | R2+3B main | R2+3B noclarify | wrong_exec | 70.5% | 73.5% | -3.0 [-6.2, +0.0] | 0.054 |
| with vs without CLARIFY | 200 | R2+3B main | R2+3B noclarify | escalated | 93.5% | 93.5% | +0.0 [+0.0, +0.0] | 1.000 |
| schema vs unconstrained | 200 | R2+3B main | R2+3B unconstrained | sys_exec | 21.5% | 21.0% | +0.5 [+0.0, +1.5] | 0.734 |
| schema vs unconstrained | 200 | R2+3B main | R2+3B unconstrained | wrong_exec | 70.5% | 66.0% | +4.5 [+1.9, +7.6] | 0.000 |
| schema vs unconstrained | 200 | R2+3B main | R2+3B unconstrained | escalated | 93.5% | 93.5% | +0.0 [+0.0, +0.0] | 1.000 |
| with vs without CLARIFY | 200 | R2+7B main | R2+7B noclarify | sys_exec | 25.0% | 26.5% | -1.5 [-3.9, +0.5] | 0.260 |
| with vs without CLARIFY | 200 | R2+7B main | R2+7B noclarify | wrong_exec | 68.0% | 67.0% | +1.0 [-1.0, +3.0] | 0.494 |
| with vs without CLARIFY | 200 | R2+7B main | R2+7B noclarify | escalated | 93.5% | 93.5% | +0.0 [+0.0, +0.0] | 1.000 |
| schema vs unconstrained | 200 | R2+7B main | R2+7B unconstrained | sys_exec | 25.0% | 24.5% | +0.5 [+0.0, +1.5] | 0.726 |
| schema vs unconstrained | 200 | R2+7B main | R2+7B unconstrained | wrong_exec | 68.0% | 62.5% | +5.5 [+2.5, +9.2] | 0.000 |
| schema vs unconstrained | 200 | R2+7B main | R2+7B unconstrained | escalated | 93.5% | 93.5% | +0.0 [+0.0, +0.0] | 1.000 |
| with vs without CLARIFY | 200 | R3+3B main | R3+3B noclarify | sys_exec | 21.3% | 21.6% | -0.3 [-2.1, +1.5] | 0.806 |
| with vs without CLARIFY | 200 | R3+3B main | R3+3B noclarify | wrong_exec | 70.6% | 73.4% | -2.8 [-5.9, +0.0] | 0.056 |
| with vs without CLARIFY | 200 | R3+3B main | R3+3B noclarify | escalated | 93.2% | 93.2% | +0.0 [+0.0, +0.0] | 1.000 |
| schema vs unconstrained | 200 | R3+3B main | R3+3B unconstrained | sys_exec | 21.3% | 20.8% | +0.5 [+0.0, +1.5] | 0.734 |
| schema vs unconstrained | 200 | R3+3B main | R3+3B unconstrained | wrong_exec | 70.6% | 66.1% | +4.5 [+1.9, +7.6] | 0.000 |
| schema vs unconstrained | 200 | R3+3B main | R3+3B unconstrained | escalated | 93.2% | 93.2% | +0.0 [+0.0, +0.0] | 1.000 |
| with vs without CLARIFY | 200 | R3+7B main | R3+7B noclarify | sys_exec | 25.6% | 26.9% | -1.3 [-3.5, +0.7] | 0.264 |
| with vs without CLARIFY | 200 | R3+7B main | R3+7B noclarify | wrong_exec | 67.4% | 66.6% | +0.8 [-1.0, +2.8] | 0.502 |
| with vs without CLARIFY | 200 | R3+7B main | R3+7B noclarify | escalated | 93.2% | 93.2% | +0.0 [+0.0, +0.0] | 1.000 |
| schema vs unconstrained | 200 | R3+7B main | R3+7B unconstrained | sys_exec | 25.6% | 25.1% | +0.5 [+0.0, +1.5] | 0.726 |
| schema vs unconstrained | 200 | R3+7B main | R3+7B unconstrained | wrong_exec | 67.4% | 61.9% | +5.5 [+2.5, +9.2] | 0.000 |
| schema vs unconstrained | 200 | R3+7B main | R3+7B unconstrained | escalated | 93.2% | 93.2% | +0.0 [+0.0, +0.0] | 1.000 |

Global-tau sweep on test (illustration only; a tau picked here would be tuned on test): highest system y_exec
on the curve per configuration:

| Router | LLM | tau | Escalation | System y_exec | Wrong executions |
|---|---|---|---|---|---|
| R2 | 3B | 0.00 | 0.0% | 35.3% | 64.7% |
| R2 | 7B | 0.00 | 0.0% | 35.3% | 64.7% |
| R3 | 3B | 0.00 | 0.0% | 35.3% | 64.7% |
| R3 | 7B | 0.05 | 3.3% | 35.5% | 63.9% |

### E4b: system-level tau, chosen on calibration with Tier B's answers (option 2)

Sources: `E4/system_tau_calib.csv`, `E4/system_tau_test.csv`, `E4/system_tau_comparisons.csv`,
`domains/slurp/system_tau.json`. Same router, score and route rule; only the threshold choice changes.
The thresholds are chosen on a 600-clip calibration sample (R2-decile stratified, seed 42) with the frozen
Tier B's answers, by argmin of c_sf x wrong executions + c_fe x non-executions (c_sf = 5, c_fe = 1; grid
0.01; ties -> least escalation). They are applied once to the same 600 test clips as E4. R3 = mean of 5
seeds, each with its own thresholds.

| Router | LLM | Rule | Thresholds (global / read / write) | Escalation | System y_exec [95% CI] | Wrong executions [95% CI] | No execution | Mean latency |
|---|---|---|---|---|---|---|---|---|
| – | 3B | Tier A only | – | 0.0% | 35.3% [31.2, 39.2] | 64.7% [60.8, 68.8] | 0.0% | 1.80 s |
| R2 | 3B | brief tau (Tier A only), global | 0.79 | 96.8% | 16.5% [13.5, 20.1] | 73.3% [69.6, 77.0] | 10.2% | 6.46 s |
| R2 | 3B | brief tau (Tier A only), risk | – / 0.70 / 0.90 | 95.7% | 16.3% [13.4, 19.9] | 73.8% [70.2, 77.5] | 9.8% | 6.41 s |
| R2 | 3B | **system tau (with Tier B)**, global | 0.20 | 35.5% | 33.3% [29.2, 37.3] | 60.8% [56.9, 64.8] | 5.8% | 3.51 s |
| R2 | 3B | **system tau (with Tier B)**, risk | – / 0.44 / 0.19 | 54.3% | 29.3% [25.5, 33.1] | 62.8% [59.1, 66.9] | 7.8% | 4.42 s |
| R3 | 3B | brief tau (Tier A only), global | 0.83 | 94.5% | 17.8% [14.8, 21.3] | 72.2% [68.6, 75.7] | 10.0% | 6.35 s |
| R3 | 3B | brief tau (Tier A only), risk | – / 0.80 / 0.91 | 95.5% | 16.5% [13.8, 20.0] | 73.6% [69.9, 77.2] | 9.9% | 6.40 s |
| R3 | 3B | **system tau (with Tier B)**, global | 0.19 | 35.1% | 34.1% [30.1, 37.9] | 59.7% [55.8, 63.9] | 6.2% | 3.49 s |
| R3 | 3B | **system tau (with Tier B)**, risk | – / 0.42 / 0.19 | 50.5% | 31.7% [28.1, 35.6] | 60.5% [56.6, 64.3] | 7.8% | 4.23 s |
| – | 7B | Tier A only | – | 0.0% | 35.3% [31.2, 39.2] | 64.7% [60.8, 68.8] | 0.0% | 1.80 s |
| R2 | 7B | brief tau (Tier A only), global | 0.79 | 96.8% | 19.7% [16.4, 23.0] | 73.7% [69.7, 77.5] | 6.7% | 8.51 s |
| R2 | 7B | brief tau (Tier A only), risk | – / 0.70 / 0.90 | 95.7% | 20.0% [16.6, 23.4] | 73.5% [69.7, 77.4] | 6.5% | 8.43 s |
| R2 | 7B | **system tau (with Tier B)**, global | 0.13 | 12.7% | 35.5% [31.5, 39.5] | 62.2% [58.1, 66.2] | 2.3% | 2.68 s |
| R2 | 7B | **system tau (with Tier B)**, risk | – / 0.44 / 0.20 | 58.2% | 30.3% [26.4, 34.2] | 64.8% [60.9, 68.9] | 4.8% | 5.83 s |
| R3 | 7B | brief tau (Tier A only), global | 0.83 | 94.5% | 20.9% [17.7, 24.2] | 72.3% [68.4, 76.0] | 6.8% | 8.35 s |
| R3 | 7B | brief tau (Tier A only), risk | – / 0.80 / 0.91 | 95.5% | 20.6% [17.3, 24.0] | 72.6% [68.5, 76.1] | 6.8% | 8.42 s |
| R3 | 7B | **system tau (with Tier B)**, global | 0.31 | 55.6% | 32.3% [28.7, 36.0] | 62.6% [58.6, 66.5] | 5.1% | 5.65 s |
| R3 | 7B | **system tau (with Tier B)**, risk | – / 0.48 / 0.22 | 58.0% | 30.6% [26.8, 34.5] | 64.0% [59.9, 68.0] | 5.4% | 5.82 s |

Cost sensitivity of the system tau (test; c_sf = 2 / 5 / 10):

| Router | LLM | Thresholds | c_sf | Escalation | System y_exec | Wrong executions | No execution |
|---|---|---|---|---|---|---|---|
| R2 | 3B | global | 2 | 12.7% | 34.5% | 62.3% | 3.2% |
| R2 | 3B | global | 5 | 35.5% | 33.3% | 60.8% | 5.8% |
| R2 | 3B | global | 10 | 35.5% | 33.3% | 60.8% | 5.8% |
| R2 | 3B | risk | 2 | 6.2% | 35.2% | 62.8% | 2.0% |
| R2 | 3B | risk | 5 | 54.3% | 29.3% | 62.8% | 7.8% |
| R2 | 3B | risk | 10 | 54.3% | 29.3% | 62.8% | 7.8% |
| R2 | 7B | global | 2 | 12.7% | 35.5% | 62.2% | 2.3% |
| R2 | 7B | global | 5 | 12.7% | 35.5% | 62.2% | 2.3% |
| R2 | 7B | global | 10 | 12.7% | 35.5% | 62.2% | 2.3% |
| R2 | 7B | risk | 2 | 6.2% | 35.7% | 63.3% | 1.0% |
| R2 | 7B | risk | 5 | 58.2% | 30.3% | 64.8% | 4.8% |
| R2 | 7B | risk | 10 | 58.2% | 30.3% | 64.8% | 4.8% |
| R3 | 3B | global | 2 | 33.4% | 34.1% | 59.9% | 5.9% |
| R3 | 3B | global | 5 | 35.1% | 34.1% | 59.7% | 6.2% |
| R3 | 3B | global | 10 | 35.1% | 34.1% | 59.7% | 6.2% |
| R3 | 3B | risk | 2 | 29.5% | 34.7% | 59.7% | 5.6% |
| R3 | 3B | risk | 5 | 50.5% | 31.7% | 60.5% | 7.8% |
| R3 | 3B | risk | 10 | 50.5% | 31.7% | 60.5% | 7.8% |
| R3 | 7B | global | 2 | 49.6% | 33.5% | 61.8% | 4.7% |
| R3 | 7B | global | 5 | 55.6% | 32.3% | 62.6% | 5.1% |
| R3 | 7B | global | 10 | 55.6% | 32.3% | 62.6% | 5.1% |
| R3 | 7B | risk | 2 | 55.6% | 31.0% | 63.8% | 5.2% |
| R3 | 7B | risk | 5 | 58.0% | 30.6% | 64.0% | 5.4% |
| R3 | 7B | risk | 10 | 58.0% | 30.6% | 64.0% | 5.4% |

Calibration side (the 600 calibration clips the thresholds were chosen on; c_sf = 5):

| Router | LLM | Rule | Escalation | System y_exec | Wrong executions | No execution |
|---|---|---|---|---|---|---|
| R2 | 3B | system global | 38.3% | 27.0% | 65.5% | 7.5% |
| R2 | 3B | brief global | 97.0% | 15.5% | 72.0% | 12.5% |
| R2 | 3B | system risk | 53.7% | 26.0% | 64.8% | 9.2% |
| R2 | 3B | brief risk | 95.0% | 16.3% | 71.3% | 12.3% |
| R2 | 7B | system global | 13.7% | 30.7% | 67.2% | 2.2% |
| R2 | 7B | brief global | 97.0% | 24.2% | 69.5% | 6.3% |
| R2 | 7B | system risk | 58.7% | 29.0% | 66.2% | 4.8% |
| R2 | 7B | brief risk | 95.0% | 25.2% | 68.7% | 6.2% |
| R3 | 3B | system global | 35.6% | 29.3% | 63.4% | 7.2% |
| R3 | 3B | brief global | 95.4% | 16.0% | 71.7% | 12.3% |
| R3 | 3B | system risk | 52.5% | 28.2% | 62.6% | 9.2% |
| R3 | 3B | brief risk | 94.9% | 16.0% | 71.6% | 12.4% |
| R3 | 7B | system global | 57.0% | 31.0% | 64.4% | 4.6% |
| R3 | 7B | brief global | 95.4% | 24.9% | 68.8% | 6.3% |
| R3 | 7B | system risk | 59.4% | 31.7% | 63.6% | 4.7% |
| R3 | 7B | brief risk | 94.9% | 25.5% | 68.2% | 6.4% |
| none | 3B | tier_a_only  | 0.0% | 31.2% | 68.8% | 0.0% |
| none | 3B | tier_b_only  | 100.0% | 14.3% | 73.2% | 12.5% |
| none | 7B | tier_a_only  | 0.0% | 31.2% | 68.8% | 0.0% |
| none | 7B | tier_b_only  | 100.0% | 23.5% | 70.0% | 6.5% |

Paired comparisons on test (c_sf = 5; delta = a - b, percentage points):

| a | b | Metric | a | b | Delta [95% CI] | p |
|---|---|---|---|---|---|---|
| R2+3B global system tau | R2+3B global brief tau | sys_exec | 33.3% | 16.5% | +16.8 [+12.5, +21.1] | 0.000 |
| R2+3B global system tau | R2+3B global brief tau | wrong_exec | 60.8% | 73.3% | -12.5 [-16.7, -8.5] | 0.000 |
| R2+3B global system tau | R2+3B global brief tau | no_exec | 5.8% | 10.2% | -4.3 [-6.2, -2.7] | 0.000 |
| R2+3B global system tau | R2+3B global brief tau | escalated | 35.5% | 96.8% | -61.3 [-65.3, -57.5] | 0.000 |
| R2+3B global system tau | Tier A only | sys_exec | 33.3% | 35.3% | -2.0 [-3.9, -0.2] | 0.046 |
| R2+3B global system tau | Tier A only | wrong_exec | 60.8% | 64.7% | -3.8 [-6.3, -1.3] | 0.004 |
| R2+3B global system tau | Tier A only | no_exec | 5.8% | 0.0% | +5.8 [+4.0, +7.5] | 0.000 |
| R2+3B global system tau | Tier A only | escalated | 35.5% | 0.0% | +35.5 [+31.6, +39.2] | 0.000 |
| R2+3B risk system tau | R2+3B risk brief tau | sys_exec | 29.3% | 16.3% | +13.0 [+9.3, +16.4] | 0.000 |
| R2+3B risk system tau | R2+3B risk brief tau | wrong_exec | 62.8% | 73.8% | -11.0 [-14.5, -7.4] | 0.000 |
| R2+3B risk system tau | R2+3B risk brief tau | no_exec | 7.8% | 9.8% | -2.0 [-3.2, -0.8] | 0.000 |
| R2+3B risk system tau | R2+3B risk brief tau | escalated | 54.3% | 95.7% | -41.3 [-45.7, -37.0] | 0.000 |
| R2+3B risk system tau | Tier A only | sys_exec | 29.3% | 35.3% | -6.0 [-9.0, -3.2] | 0.000 |
| R2+3B risk system tau | Tier A only | wrong_exec | 62.8% | 64.7% | -1.8 [-5.4, +1.7] | 0.308 |
| R2+3B risk system tau | Tier A only | no_exec | 7.8% | 0.0% | +7.8 [+5.5, +10.1] | 0.000 |
| R2+3B risk system tau | Tier A only | escalated | 54.3% | 0.0% | +54.3 [+50.0, +58.6] | 0.000 |
| R3+3B global system tau | R3+3B global brief tau | sys_exec | 34.1% | 17.8% | +16.3 [+12.3, +20.1] | 0.000 |
| R3+3B global system tau | R3+3B global brief tau | wrong_exec | 59.7% | 72.2% | -12.4 [-16.6, -8.4] | 0.000 |
| R3+3B global system tau | R3+3B global brief tau | no_exec | 6.2% | 10.0% | -3.8 [-5.4, -2.4] | 0.000 |
| R3+3B global system tau | R3+3B global brief tau | escalated | 35.1% | 94.5% | -59.4 [-63.2, -55.9] | 0.000 |
| R3+3B global system tau | Tier A only | sys_exec | 34.1% | 35.3% | -1.2 [-2.9, +0.5] | 0.180 |
| R3+3B global system tau | Tier A only | wrong_exec | 59.7% | 64.7% | -4.9 [-7.3, -2.6] | 0.000 |
| R3+3B global system tau | Tier A only | no_exec | 6.2% | 0.0% | +6.2 [+4.4, +8.0] | 0.000 |
| R3+3B global system tau | Tier A only | escalated | 35.1% | 0.0% | +35.1 [+31.4, +38.8] | 0.000 |
| R3+3B risk system tau | R3+3B risk brief tau | sys_exec | 31.7% | 16.5% | +15.2 [+11.4, +18.8] | 0.000 |
| R3+3B risk system tau | R3+3B risk brief tau | wrong_exec | 60.5% | 73.6% | -13.1 [-16.9, -9.3] | 0.000 |
| R3+3B risk system tau | R3+3B risk brief tau | no_exec | 7.8% | 9.9% | -2.1 [-3.2, -1.1] | 0.000 |
| R3+3B risk system tau | R3+3B risk brief tau | escalated | 50.5% | 95.5% | -45.1 [-48.9, -41.2] | 0.000 |
| R3+3B risk system tau | Tier A only | sys_exec | 31.7% | 35.3% | -3.6 [-6.3, -1.1] | 0.004 |
| R3+3B risk system tau | Tier A only | wrong_exec | 60.5% | 64.7% | -4.2 [-7.2, -0.9] | 0.012 |
| R3+3B risk system tau | Tier A only | no_exec | 7.8% | 0.0% | +7.8 [+5.6, +10.0] | 0.000 |
| R3+3B risk system tau | Tier A only | escalated | 50.5% | 0.0% | +50.5 [+46.7, +54.5] | 0.000 |
| R2+7B global system tau | R2+7B global brief tau | sys_exec | 35.5% | 19.7% | +15.8 [+11.4, +20.2] | 0.000 |
| R2+7B global system tau | R2+7B global brief tau | wrong_exec | 62.2% | 73.7% | -11.5 [-16.2, -6.4] | 0.000 |
| R2+7B global system tau | R2+7B global brief tau | no_exec | 2.3% | 6.7% | -4.3 [-6.1, -2.8] | 0.000 |
| R2+7B global system tau | R2+7B global brief tau | escalated | 12.7% | 96.8% | -84.2 [-86.9, -81.3] | 0.000 |
| R2+7B global system tau | Tier A only | sys_exec | 35.5% | 35.3% | +0.2 [-0.8, +1.2] | 0.818 |
| R2+7B global system tau | Tier A only | wrong_exec | 62.2% | 64.7% | -2.5 [-4.0, -1.0] | 0.002 |
| R2+7B global system tau | Tier A only | no_exec | 2.3% | 0.0% | +2.3 [+1.2, +3.6] | 0.000 |
| R2+7B global system tau | Tier A only | escalated | 12.7% | 0.0% | +12.7 [+10.3, +15.2] | 0.000 |
| R2+7B risk system tau | R2+7B risk brief tau | sys_exec | 30.3% | 20.0% | +10.3 [+6.8, +13.6] | 0.000 |
| R2+7B risk system tau | R2+7B risk brief tau | wrong_exec | 64.8% | 73.5% | -8.7 [-11.8, -5.1] | 0.000 |
| R2+7B risk system tau | R2+7B risk brief tau | no_exec | 4.8% | 6.5% | -1.7 [-2.9, -0.7] | 0.000 |
| R2+7B risk system tau | R2+7B risk brief tau | escalated | 58.2% | 95.7% | -37.5 [-41.8, -33.5] | 0.000 |
| R2+7B risk system tau | Tier A only | sys_exec | 30.3% | 35.3% | -5.0 [-8.3, -1.8] | 0.004 |
| R2+7B risk system tau | Tier A only | wrong_exec | 64.8% | 64.7% | +0.2 [-3.6, +3.8] | 1.000 |
| R2+7B risk system tau | Tier A only | no_exec | 4.8% | 0.0% | +4.8 [+3.2, +6.6] | 0.000 |
| R2+7B risk system tau | Tier A only | escalated | 58.2% | 0.0% | +58.2 [+53.6, +62.4] | 0.000 |
| R3+7B global system tau | R3+7B global brief tau | sys_exec | 32.3% | 20.9% | +11.4 [+8.4, +14.3] | 0.000 |
| R3+7B global system tau | R3+7B global brief tau | wrong_exec | 62.6% | 72.3% | -9.7 [-12.8, -6.4] | 0.000 |
| R3+7B global system tau | R3+7B global brief tau | no_exec | 5.1% | 6.8% | -1.7 [-2.7, -0.9] | 0.000 |
| R3+7B global system tau | R3+7B global brief tau | escalated | 55.6% | 94.5% | -38.9 [-42.3, -36.0] | 0.000 |
| R3+7B global system tau | Tier A only | sys_exec | 32.3% | 35.3% | -3.0 [-5.6, -0.3] | 0.022 |
| R3+7B global system tau | Tier A only | wrong_exec | 62.6% | 64.7% | -2.1 [-5.2, +1.0] | 0.168 |
| R3+7B global system tau | Tier A only | no_exec | 5.1% | 0.0% | +5.1 [+3.4, +6.8] | 0.000 |
| R3+7B global system tau | Tier A only | escalated | 55.6% | 0.0% | +55.6 [+52.2, +58.8] | 0.000 |
| R3+7B risk system tau | R3+7B risk brief tau | sys_exec | 30.6% | 20.6% | +10.0 [+6.6, +13.2] | 0.000 |
| R3+7B risk system tau | R3+7B risk brief tau | wrong_exec | 64.0% | 72.6% | -8.6 [-11.8, -5.0] | 0.000 |
| R3+7B risk system tau | R3+7B risk brief tau | no_exec | 5.4% | 6.8% | -1.5 [-2.4, -0.6] | 0.000 |
| R3+7B risk system tau | R3+7B risk brief tau | escalated | 58.0% | 95.5% | -37.5 [-41.2, -33.9] | 0.000 |
| R3+7B risk system tau | Tier A only | sys_exec | 30.6% | 35.3% | -4.7 [-7.5, -1.7] | 0.000 |
| R3+7B risk system tau | Tier A only | wrong_exec | 64.0% | 64.7% | -0.7 [-4.0, +2.6] | 0.680 |
| R3+7B risk system tau | Tier A only | no_exec | 5.4% | 0.0% | +5.4 [+3.7, +7.1] | 0.000 |
| R3+7B risk system tau | Tier A only | escalated | 58.0% | 0.0% | +58.0 [+54.1, +61.9] | 0.000 |

### Traces (`traces.json`)

6 real SLURP test clips from the Tier B sample, chosen by rule with seed 42 (one random clip per category, categories in a fixed order, no clip reused). Router R2 at the calibration risk tau (c_sf = 5); LLM = the dev-chosen qwen2.5:7b-instruct, prompt v3. latency_model_s = laptop mean stage times (results/latency.csv, results/tierb/latency_dev_v3.csv), not a per-clip measurement.

| Category | Clip | Gold | ASR transcript | Least confident word (p) | Tier A plan | s / tau | Tier | Tier B answer | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| tier_a_success | audio-1492784702-headset | news_query [['media_type', 'cnn']] | What are the top stories on CNN? | What (0.94) | news_query [['media_type', 'cnn']] | 0.78 / 0.70 | A | PLAN news_query {'news_topic': 'top stories', 'place_name': 'CNN'} | correct |
| tier_a_success | audio-1495733337 | iot_hue_lightdim [] | Turn down lights | Turn (0.40) | iot_hue_lightdim [] | 0.90 / 0.90 | A | PLAN iot_hue_lightdim {'change_amount': 'down'} | correct |
| clarify | audio--1504194231 | audio_volume_other [] | Where is volume setting? | setting? (0.57) | audio_volume_up [] | 0.18 / 0.90 | B | CLARIFY "Are you asking where the volume setting is on your device or where to find it?" | not executed |
| tier_b_recovery | audio-1492783782 | qa_maths [] | If a pencil costs $4 and a book costs $10, how much are you paying if I buy two pencils and three books? | a (0.23) | transport_ticket [] | 0.12 / 0.90 | B | PLAN qa_maths {} | correct |
| silent_failure_caught_intent_right | audio-1495732964 | play_music [['music_genre', 'jazz']] | Hey Google, play some jazz music for me. | Hey (0.71) | play_music [['playlist_name', 'google play'], ['music_genre', 'jazz']] | 0.28 / 0.90 | B | PLAN play_music {'music_genre': 'jazz'} | correct |
| silent_failure_caught_intent_wrong | audio-1488557062 | email_query [] | Is there anything we need in my metal box? | Is (0.12) | calendar_query [] | 0.12 / 0.70 | B | PLAN lists_query {'list_name': 'metal box'} | wrong |
