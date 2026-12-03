# Step 10c: hold 1.0 s, from scratch and fine-tuned

Final models, 8 training seeds x 500 episodes (seeds 80,000-80,499, fresh), on the hold task (full task, hold 1.0 s, slot-first).

| Policy | success | 95% CI | crash | timeout | held on arrival | FRONT | BACK | LEFT | RIGHT |
|---|---|---|---|---|---|---|---|---|---|
| scratch | 3422/4000 (85.5%) | 84.4%-86.6% | 13.7% | 0.8% | 81.5% | 70.9% | 91.7% | 91.5% | 89.3% |
| finetune | 3572/4000 (89.3%) | 88.3%-90.2% | 10.5% | 0.2% | 87.7% | 78.0% | 94.2% | 91.8% | 94.2% |
| zero_shot | 879/4000 (22.0%) | 20.7%-23.3% | 49.7% | 28.3% | 0.5% | 12.8% | 22.5% | 28.3% | 25.4% |
| scripted | 357/500 (71.4%) | 67.3%-75.2% | 2.4% | 26.2% | 71.4% | 60.9% | 86.5% | 66.7% | 71.1% |

**Finetune vs scratch (the bar):** +3.8 pts, 95% CI -6.4 to +13.9, p 0.41, finetune ahead on 6/8 seeds: **inconclusive**.

Per seed (success): 7: scratch 84.4%, finetune 92.8%; 10: scratch 88.8%, finetune 88.0%; 13: scratch 80.6%, finetune 90.6%; 16: scratch 95.2%, finetune 72.0%; 19: scratch 88.4%, finetune 89.4%; 22: scratch 88.2%, finetune 95.8%; 25: scratch 81.6%, finetune 92.0%; 28: scratch 77.2%, finetune 93.8%

## How episodes end

| Policy | entered the box | median speed over the anchor at first entry (m/s) | entries > 5 m/s faster | median longest stay (decisions) | first exit: overshoot / fell back / sideways |
|---|---|---|---|---|---|
| scratch | 86.9% | +5.3 | 59.8% | 10 | 170 / 0 / 29 |
| finetune | 90.0% | +4.6 | 38.0% | 10 | 55 / 2 / 18 |
| zero_shot | 90.9% | +12.0 | 99.9% | 5 | 3495 / 0 / 70 |
| scripted | 71.6% | +3.9 | 17.0% | 10.0 | 0 / 1 / 0 |

## Round-3 training curves (training episodes, mean of 8 seeds)

| transitions | scratch | finetune | finetune - scratch (paired) |
|---|---|---|---|
| 200,000 | 87.2% | 52.7% | -34.4 pts, p 2.7e-05, ahead 0/8 |
| 400,000 | 87.4% | 83.5% | -3.9 pts, p 0.08, ahead 3/8 |
| 600,000 | 88.0% | 86.7% | -1.3 pts, p 0.23, ahead 3/8 |
| 800,000 | 88.8% | 88.8% | +0.1 pts, p 0.88, ahead 3/8 |
| 1,000,000 | 88.1% | 88.3% | +0.2 pts, p 0.69, ahead 5/8 |
| 1,200,000 | 88.1% | 88.9% | +0.9 pts, p 0.095, ahead 6/8 |
| 1,400,000 | 87.5% | 89.2% | +1.7 pts, p 0.0045, ahead 7/8 |
| 1,600,000 | 88.3% | 88.9% | +0.6 pts, p 0.33, ahead 5/8 |
| 1,800,000 | 88.8% | 89.5% | +0.7 pts, p 0.063, ahead 7/8 |
| 2,000,000 | 89.0% | 89.6% | +0.6 pts, p 0.31, ahead 5/8 |

Scratch pipeline, last 200k of the earlier rounds (their own practice task): E1_n256_h10 80.3%, O2_c1w0t4_n256_h10 91.8%.

## By slot: success (crash) on the hold task, against the reach task (predictions 4 and 5)

| Policy | FRONT | BACK | LEFT | RIGHT |
|---|---|---|---|---|
| scratch | 70.9% (28.9%) | 91.7% (8.2%) | 91.5% (7.0%) | 89.3% (9.3%) |
| finetune | 78.0% (21.8%) | 94.2% (5.8%) | 91.8% (7.8%) | 94.2% (5.5%) |
| zero_shot | 12.8% (54.2%) | 22.5% (64.4%) | 28.3% (44.1%) | 25.4% (33.3%) |
| scripted | 60.9% (5.3%) | 86.5% (1.5%) | 66.7% (2.5%) | 71.1% (0.0%) |
| reach task, adopted recipe (10a) | 77.2% | 95.6% | 93.8% | 92.4% |
| scratch minus reach task | -6.3 pts | -3.8 pts | -2.3 pts | -3.2 pts |
| finetune minus reach task | +0.8 pts | -1.4 pts | -2.0 pts | +1.8 pts |

## Failure modes (counts over all episodes)

- **scratch:** crash before reaching 525, left the box (overshoot) 31, crash in box 17, crash after leaving 5
- **finetune:** crash before reaching 401, crash in box 16, left the box (overshoot) 9, crash after leaving 2
- **zero_shot:** crash after leaving 1553, left the box (overshoot) 1093, crash before reaching 354, crash in box 82, left the box (sideways) 30, never reached 9
- **scripted:** never reached 130, crash before reaching 12, left the box (fell_back) 1
