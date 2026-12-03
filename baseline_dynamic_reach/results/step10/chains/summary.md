# Consecutive goals, re-run on F3_c1w0t4_n256_h10 (Step 9's chains on new chain seeds, evaluation only)

Model F3_c1w0t4_n256_h10, seeds 7, 10, 13, 16, 19, 22, 25, 28; the scripted driver as yardstick. 500 chains per condition (chain seeds 81,000–81,499), up to 5 goals, 25 s per goal. Score per goal: +1 reached, −1 crash, 0 timeout or lost anchor. Every chained goal passed the feasibility check (time needed ≤ 15.72 s, the 95th percentile of goals drawn at reset).

**Goal 1 against the ordinary episode** (first 50 chains of every policy and condition): identical outcome and length in all.

## Both drivers: goal 1 against goals 2–5

Added after the results; it is not part of the bar. Each driver's later goals start where its own previous goal ended, so the two drivers face different later goals, and the scripted driver gets to goal 2 less often (a goal-1 timeout ends its chain). The scripted driver reads the true state, so 'origin kept' is identical to 'new car' for it.

| Condition | Driver | Goal 1: reached / crash / timeout | Goal 1 score | Goals 2–5 (n) | Goals 2–5: reached / crash / timeout | Goals 2–5 score | Drop |
|---|---|---|---|---|---|---|---|
| new car | model (8 seeds pooled) | 89.0% / 10.8% / 0.2% | +0.781 | 7158 | 64.8% / 32.8% / 2.4% | +0.320 | +0.462 |
| new car | scripted | 72.4% / 2.0% / 25.6% | +0.704 | 645 | 50.7% / 0.5% / 48.8% | +0.502 | +0.202 |
| same car | model (8 seeds pooled) | 89.0% / 10.8% / 0.2% | +0.781 | 5082 | 67.3% / 27.6% / 5.2% | +0.397 | +0.385 |
| same car | scripted | 72.4% / 2.0% / 25.6% | +0.704 | 614 | 86.6% / 0.3% / 13.0% | +0.863 | -0.159 |
| origin kept | model (8 seeds pooled) | 89.0% / 10.8% / 0.2% | +0.781 | 6539 | 51.6% / 39.4% / 9.0% | +0.123 | +0.659 |
| origin kept | scripted | 72.4% / 2.0% / 25.6% | +0.704 | 645 | 50.7% / 0.5% / 48.8% | +0.502 | +0.202 |

## Condition: new car

| Seed | Goal 1 score | Goals 2–5 score | Goals 2–5 (n) | Drop |
|---:|---:|---:|---:|---:|
| 7 | +0.854 | +0.313 | 872 | +0.541 |
| 10 | +0.738 | +0.221 | 838 | +0.517 |
| 13 | +0.812 | +0.315 | 915 | +0.497 |
| 16 | +0.468 | +0.084 | 656 | +0.384 |
| 19 | +0.804 | +0.326 | 906 | +0.478 |
| 22 | +0.856 | +0.469 | 1019 | +0.387 |
| 25 | +0.880 | +0.434 | 1011 | +0.446 |
| 28 | +0.840 | +0.294 | 941 | +0.546 |

**Drop** (goal 1 − goals 2–5, paired over 8 seeds): +0.475 (95% interval +0.421 to +0.528, p 0.000). **Verdict: breaks.**

**Against the scripted driver's drop** (added after the results, not part of the bar): the scripted driver's drop is +0.202, so the model's extra drop is +0.273 (95% interval +0.220 to +0.326, p 0.000; one-sample t over the 8 seeds with the scripted drop held fixed, so the scripted driver's own sampling noise is not included).

Pairs the scripted driver reaches in under 20% of goals (flagged as possibly infeasible): back→front. Without them: +0.438 (95% +0.384 to +0.492, p 0.000), breaks.

**By goal** (model: all 8 seeds pooled; a goal counts if its chain got to it):

| Goal | Model goals | Reached | Crash | Timeout | Score | Scripted goals | Scripted score |
|---|---|---|---|---|---|---|---|
| 1 | 4000 | 89.0% | 10.8% | 0.2% | +0.781 | 500 | +0.704 |
| 2 | 3559 | 66.7% | 30.2% | 3.1% | +0.365 | 362 | +0.525 |
| 3 | 2302 | 60.1% | 38.2% | 1.7% | +0.219 | 192 | +0.406 |
| 4 | 1044 | 65.7% | 32.8% | 1.5% | +0.330 | 70 | +0.586 |
| 5 | 253 | 77.1% | 20.2% | 2.8% | +0.569 | 21 | +0.714 |

**How chains end** (share of chains):

| End | Model | Scripted |
|---|---|---|
| all goals reached | 4.9% | 3.0% |
| crash | 69.5% | 2.6% |
| no car in range | 20.8% | 5.8% |
| no feasible goal | 0.4% | 0.0% |
| timeout | 4.5% | 88.6% |

Goals reached per chain: model 2.05 (seeds 1.95, 1.88, 2.10, 1.42, 2.09, 2.42, 2.38, 2.13), scripted 1.38.

Crashes in a goal's first 3 s: goals 2–5 1094 of 7158 goals (15.3%); goal 1 87 of 4000 (2.2%).

Feasibility check at the model's switches: 2628 of 53547 candidate goals removed (4.9%).

**From slot → to slot** (goals 2–5; model pooled over seeds):

| Pair | Model goals | Reached | Crash | Timeout | Score | Time needed (median s) | Scripted goals | Scripted reached |  |
|---|---|---|---|---|---|---|---|---|---|
| back → back | 765 | 64.2% | 35.6% | 0.3% | +0.286 | 8.2 | 89 | 62.9% |  |
| back → front | 561 | 44.6% | 54.7% | 0.7% | -0.102 | 12.4 | 55 | 16.4% | flagged |
| back → left | 495 | 53.9% | 45.5% | 0.6% | +0.085 | 9.4 | 48 | 33.3% |  |
| back → right | 516 | 55.8% | 42.4% | 1.7% | +0.134 | 10.0 | 56 | 30.4% |  |
| front → back | 466 | 81.1% | 16.5% | 2.4% | +0.646 | 7.4 | 38 | 71.1% |  |
| front → front | 317 | 50.8% | 44.5% | 4.7% | +0.063 | 11.1 | 31 | 25.8% |  |
| front → left | 333 | 65.5% | 30.3% | 4.2% | +0.351 | 9.0 | 22 | 63.6% |  |
| front → right | 325 | 60.0% | 36.0% | 4.0% | +0.240 | 8.7 | 25 | 40.0% |  |
| left → back | 650 | 82.2% | 17.1% | 0.8% | +0.651 | 6.7 | 56 | 73.2% |  |
| left → front | 412 | 59.0% | 39.3% | 1.7% | +0.197 | 11.7 | 40 | 55.0% |  |
| left → left | 267 | 80.9% | 18.0% | 1.1% | +0.629 | 9.2 | 26 | 61.5% |  |
| left → right | 320 | 63.1% | 34.4% | 2.5% | +0.287 | 9.5 | 22 | 31.8% |  |
| right → back | 511 | 78.1% | 18.2% | 3.7% | +0.599 | 8.4 | 50 | 80.0% |  |
| right → front | 509 | 52.7% | 41.7% | 5.7% | +0.110 | 11.6 | 32 | 40.6% |  |
| right → left | 302 | 77.2% | 19.2% | 3.6% | +0.579 | 9.4 | 26 | 57.7% |  |
| right → right | 409 | 72.1% | 23.2% | 4.6% | +0.489 | 7.6 | 29 | 55.2% |  |

## Condition: same car

| Seed | Goal 1 score | Goals 2–5 score | Goals 2–5 (n) | Drop |
|---:|---:|---:|---:|---:|
| 7 | +0.854 | +0.545 | 741 | +0.309 |
| 10 | +0.738 | +0.120 | 535 | +0.618 |
| 13 | +0.812 | +0.523 | 685 | +0.289 |
| 16 | +0.468 | +0.217 | 520 | +0.251 |
| 19 | +0.804 | +0.455 | 649 | +0.349 |
| 22 | +0.856 | +0.499 | 655 | +0.357 |
| 25 | +0.880 | +0.495 | 728 | +0.385 |
| 28 | +0.840 | +0.169 | 569 | +0.671 |

**Drop** (goal 1 − goals 2–5, paired over 8 seeds): +0.404 (95% interval +0.274 to +0.534, p 0.000). **Verdict: breaks.**

**Against the scripted driver's drop** (added after the results, not part of the bar): the scripted driver's drop is -0.159, so the model's extra drop is +0.563 (95% interval +0.433 to +0.693, p 0.000; one-sample t over the 8 seeds with the scripted drop held fixed, so the scripted driver's own sampling noise is not included).

Pairs the scripted driver reaches in under 20% of goals (flagged as possibly infeasible): front→back, left→right, right→left. Without them: +0.220 (95% +0.084 to +0.355, p 0.006), breaks.

**By goal** (model: all 8 seeds pooled; a goal counts if its chain got to it):

| Goal | Model goals | Reached | Crash | Timeout | Score | Scripted goals | Scripted score |
|---|---|---|---|---|---|---|---|
| 1 | 4000 | 89.0% | 10.8% | 0.2% | +0.781 | 500 | +0.704 |
| 2 | 3012 | 65.1% | 30.2% | 4.7% | +0.350 | 303 | +0.848 |
| 3 | 1260 | 70.2% | 25.0% | 4.8% | +0.452 | 164 | +0.878 |
| 4 | 535 | 70.8% | 23.4% | 5.8% | +0.475 | 87 | +0.874 |
| 5 | 275 | 70.2% | 18.9% | 10.9% | +0.513 | 60 | +0.883 |

**How chains end** (share of chains):

| End | Model | Scripted |
|---|---|---|
| all goals reached | 4.8% | 10.6% |
| crash | 45.9% | 2.4% |
| no feasible goal | 42.5% | 45.4% |
| timeout | 6.8% | 41.6% |

Goals reached per chain: model 1.74 (seeds 2.03, 1.45, 1.91, 1.34, 1.77, 1.89, 2.01, 1.57), scripted 1.79.

Crashes in a goal's first 3 s: goals 2–5 1216 of 5082 goals (23.9%); goal 1 87 of 4000 (2.2%).

Feasibility check at the model's switches: 466 of 12355 candidate goals removed (3.8%).

**From slot → to slot** (goals 2–5; model pooled over seeds):

| Pair | Model goals | Reached | Crash | Timeout | Score | Time needed (median s) | Scripted goals | Scripted reached |  |
|---|---|---|---|---|---|---|---|---|---|
| back → front | 773 | 58.0% | 41.4% | 0.6% | +0.166 | 4.1 | 104 | 91.3% |  |
| back → left | 443 | 93.9% | 5.9% | 0.2% | +0.880 | 3.2 | 56 | 96.4% |  |
| back → right | 470 | 93.2% | 6.4% | 0.4% | +0.868 | 3.2 | 69 | 92.8% |  |
| front → back | 78 | 11.5% | 28.2% | 60.3% | -0.167 | 14.4 | 14 | 0.0% | flagged |
| front → left | 187 | 45.5% | 8.0% | 46.5% | +0.374 | 13.4 | 24 | 100.0% |  |
| front → right | 208 | 73.6% | 2.4% | 24.0% | +0.712 | 13.9 | 23 | 100.0% |  |
| left → back | 587 | 63.9% | 29.5% | 6.6% | +0.344 | 7.0 | 64 | 100.0% |  |
| left → front | 528 | 87.7% | 11.2% | 1.1% | +0.765 | 4.8 | 67 | 98.5% |  |
| left → right | 269 | 0.0% | 100.0% | 0.0% | -1.000 | 4.1 | 28 | 0.0% | flagged |
| right → back | 586 | 75.8% | 23.0% | 1.2% | +0.527 | 7.2 | 68 | 100.0% |  |
| right → front | 661 | 88.8% | 8.3% | 2.9% | +0.805 | 4.8 | 76 | 97.4% |  |
| right → left | 292 | 0.0% | 100.0% | 0.0% | -1.000 | 4.2 | 21 | 0.0% | flagged |

## Condition: origin kept

| Seed | Goal 1 score | Goals 2–5 score | Goals 2–5 (n) | Drop |
|---:|---:|---:|---:|---:|
| 7 | +0.854 | +0.099 | 774 | +0.755 |
| 10 | +0.738 | +0.088 | 781 | +0.650 |
| 13 | +0.812 | +0.019 | 789 | +0.793 |
| 16 | +0.468 | +0.107 | 661 | +0.361 |
| 19 | +0.804 | +0.034 | 789 | +0.770 |
| 22 | +0.856 | +0.261 | 945 | +0.595 |
| 25 | +0.880 | +0.256 | 950 | +0.624 |
| 28 | +0.840 | +0.062 | 850 | +0.778 |

**Drop** (goal 1 − goals 2–5, paired over 8 seeds): +0.666 (95% interval +0.544 to +0.787, p 0.000). **Verdict: breaks.**

**Against the scripted driver's drop** (added after the results, not part of the bar): the scripted driver's drop is +0.202, so the model's extra drop is +0.464 (95% interval +0.342 to +0.585, p 0.000; one-sample t over the 8 seeds with the scripted drop held fixed, so the scripted driver's own sampling noise is not included).

Pairs the scripted driver reaches in under 20% of goals (flagged as possibly infeasible): back→front. Without them: +0.625 (95% +0.508 to +0.742, p 0.000), breaks.

**By goal** (model: all 8 seeds pooled; a goal counts if its chain got to it):

| Goal | Model goals | Reached | Crash | Timeout | Score | Scripted goals | Scripted score |
|---|---|---|---|---|---|---|---|
| 1 | 4000 | 89.0% | 10.8% | 0.2% | +0.781 | 500 | +0.704 |
| 2 | 3559 | 61.1% | 33.8% | 5.1% | +0.273 | 362 | +0.525 |
| 3 | 2104 | 43.7% | 46.5% | 9.8% | -0.029 | 192 | +0.406 |
| 4 | 742 | 33.6% | 45.8% | 20.6% | -0.123 | 70 | +0.586 |
| 5 | 134 | 26.9% | 39.6% | 33.6% | -0.127 | 21 | +0.714 |

**How chains end** (share of chains):

| End | Model | Scripted |
|---|---|---|
| all goals reached | 0.9% | 3.0% |
| crash | 75.2% | 2.6% |
| no car in range | 8.8% | 5.8% |
| no feasible goal | 0.2% | 0.0% |
| timeout | 14.9% | 88.6% |

Goals reached per chain: model 1.73 (seeds 1.63, 1.65, 1.65, 1.43, 1.62, 2.06, 2.07, 1.76), scripted 1.38.

Crashes in a goal's first 3 s: goals 2–5 1011 of 6539 goals (15.5%); goal 1 87 of 4000 (2.2%).

Feasibility check at the model's switches: 2387 of 50374 candidate goals removed (4.7%).

**From slot → to slot** (goals 2–5; model pooled over seeds):

| Pair | Model goals | Reached | Crash | Timeout | Score | Time needed (median s) | Scripted goals | Scripted reached |  |
|---|---|---|---|---|---|---|---|---|---|
| back → back | 691 | 53.4% | 43.3% | 3.3% | +0.101 | 8.0 | 89 | 62.9% |  |
| back → front | 517 | 28.8% | 63.4% | 7.7% | -0.346 | 12.4 | 55 | 16.4% | flagged |
| back → left | 456 | 47.1% | 45.0% | 7.9% | +0.022 | 9.4 | 48 | 33.3% |  |
| back → right | 459 | 44.4% | 49.2% | 6.3% | -0.048 | 10.1 | 56 | 30.4% |  |
| front → back | 421 | 63.9% | 28.5% | 7.6% | +0.354 | 6.9 | 38 | 71.1% |  |
| front → front | 272 | 33.8% | 53.7% | 12.5% | -0.199 | 10.7 | 31 | 25.8% |  |
| front → left | 270 | 54.1% | 32.6% | 13.3% | +0.215 | 9.0 | 22 | 63.6% |  |
| front → right | 300 | 41.0% | 45.3% | 13.7% | -0.043 | 8.6 | 25 | 40.0% |  |
| left → back | 605 | 69.8% | 22.6% | 7.6% | +0.471 | 6.6 | 56 | 73.2% |  |
| left → front | 368 | 43.2% | 44.8% | 12.0% | -0.016 | 11.7 | 40 | 55.0% |  |
| left → left | 261 | 66.7% | 25.3% | 8.0% | +0.414 | 9.2 | 26 | 61.5% |  |
| left → right | 307 | 50.5% | 41.4% | 8.1% | +0.091 | 9.5 | 22 | 31.8% |  |
| right → back | 475 | 66.3% | 25.7% | 8.0% | +0.406 | 8.2 | 50 | 80.0% |  |
| right → front | 479 | 37.2% | 46.6% | 16.3% | -0.094 | 11.6 | 32 | 40.6% |  |
| right → left | 278 | 61.2% | 26.6% | 12.2% | +0.345 | 9.3 | 26 | 57.7% |  |
| right → right | 380 | 62.4% | 29.7% | 7.9% | +0.326 | 7.5 | 29 | 55.2% |  |

## Verdicts (bar written before the run)

| Condition | Drop | 95% interval | p | Verdict | Without flagged pairs | Scripted driver's drop (added after) | Model's extra drop (added after) |
|---|---|---|---|---|---|---|---|
| new car | +0.475 | +0.421 to +0.528 | 0.000 | **breaks** | +0.438, breaks | +0.202 | +0.273 (+0.220 to +0.326) |
| same car | +0.404 | +0.274 to +0.534 | 0.000 | **breaks** | +0.220, breaks | -0.159 | +0.563 (+0.433 to +0.693) |
| origin kept | +0.666 | +0.544 to +0.787 | 0.000 | **breaks** | +0.625, breaks | +0.202 | +0.464 (+0.342 to +0.585) |
