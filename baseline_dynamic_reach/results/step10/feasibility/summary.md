# Step 10c re-scored by feasibility (added 2026-12-03, after the results; not part of any bar)

Every goal is checked with `feasibility.check` when it began: a goal is feasible if some plan in the check's library, driven on a copy of the episode with ego's real actions and the real traffic, reaches the slot and holds it within the goal's time limit without a crash. The same episodes are replayed and labelled; no new seeds are used.

## The 10c test (500 goals, seeds 80,000–80,499)

Feasible: 500 of 500 (100.0%); proved by the scripted driver 357, by the other plans 130, by the search 13. Infeasible by slot: none.

| Policy | Success, all 500 goals | Success, feasible goals only | Reached goals the check calls infeasible |
|---|---|---|---|
| finetune | 89.3% | 89.3% | 0 |
| scratch | 85.5% | 85.5% | 0 |
| zero_shot | 22.0% | 22.0% | 0 |
| scripted | 71.4% | 71.4% | 0 |

Fine-tune minus scratch on feasible goals only, paired by seed: +3.8 pts (95% interval -6.4 to +13.9, p 0.41, ahead 6/8).

## The 10c chain re-run (chain seeds 81,000–81,499)

Replayed outcomes against chain.py's saved rows: 0 mismatches over 34183 goals. First goals feasible: 499 of 500.

**Later goals that are feasible**, by what they ask of ego (model: 8 seeds pooled):

| Condition | Kind | Model goals | Feasible | Model reached, feasible goals | Model crash, feasible goals | Scripted goals | Scripted feasible |
|---|---|---|---|---|---|---|---|
| new car | ahead | 7158 | 96.8% | 66.1% | 31.5% | 645 | 99.1% |
| same car | ahead | 2875 | 98.6% | 82.6% | 16.3% | 372 | 100.0% |
| same car | fall back | 1646 | 96.7% | 66.6% | 19.1% | 193 | 100.0% |
| same car | cross the car | 561 | 99.8% | 0.0% | 100.0% | 49 | 100.0% |
| origin kept | ahead | 6539 | 96.7% | 52.5% | 38.3% | 645 | 99.1% |

**Drop (goal 1 − goals 2–5), all goals against feasible goals only** (model, paired over 8 seeds; goal 1 counts only where feasible in the second column):

| Condition | Published drop (all goals) | Drop on feasible goals | 95% interval | p | Below 0.20? |
|---|---|---|---|---|---|
| new car | +0.475 | +0.452 | +0.399 to +0.505 | 1.8e-07 | no |
| same car | +0.404 | +0.389 | +0.273 to +0.505 | 9.5e-05 | no |
| origin kept | +0.666 | +0.649 | +0.527 to +0.771 | 4.5e-06 | no |

**Misses of the check:** later goals a policy reached that the check calls infeasible: 133 of 553 infeasible later goals ({'F3_c1w0t4_n256_h10_seed10': 31, 'F3_c1w0t4_n256_h10_seed16': 6, 'F3_c1w0t4_n256_h10_seed19': 3, 'F3_c1w0t4_n256_h10_seed22': 11, 'F3_c1w0t4_n256_h10_seed25': 40, 'F3_c1w0t4_n256_h10_seed28': 26, 'F3_c1w0t4_n256_h10_seed7': 16}).

What proved later goals feasible: the scripted driver 12317, the other plans 5522, the search 2291. Computing time per later goal: median 0.2 s, mean 7.4 s.

With the plans alone (before the search was added), 2844 later goals were called infeasible and a policy reached 706 of them.

