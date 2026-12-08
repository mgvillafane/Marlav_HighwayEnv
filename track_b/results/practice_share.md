# Where six-task training practice starts

Written by [`checks/practice_share.py`](../checks/practice_share.py). Read-only: from saved training and monitoring records; nothing is simulated and no test seeds are used.

A task is drawn only after the previous one succeeds. So an episode's first task starts from the episode's start (ego 35 m behind its car; in B3's and B4's round 1, half the episodes begin from a practice start instead), and every later task starts where the task before it ended.

## 1. Training task attempts by where they start

| Runs | Episodes | Task attempts | First task of an episode | Later tasks (start where the last ended) | First-task share per 500k steps |
|---|---:|---:|---:|---:|---|
| TW1: Marcos, random tasks from scratch (4M) | 20,434 | 71,530 | 29% | 71% | 78%, 37%, 27%, 25%, 24%, 23%, 22%, 22% |
| TW3: Marcos's latest (TW2 + 3M) | 14,395 | 72,704 | 20% | 80% | 20%, 20%, 20%, 20%, 20%, 20% |
| B1 his | 109,795 | 349,792 | 31% | 69% | 81%, 45%, 31%, 27%, 25%, 24%, 23%, 23% |
| B1 ours | 101,679 | 147,030 | 69% | 31% | 87%, 82%, 81%, 76%, 69%, 63%, 57%, 53% |
| B2 r1 | 69,338 | 156,003 | 44% | 56% | 84%, 62%, 36%, 27% |
| B2 r2 | 59,912 | 250,695 | 24% | 76% | 25%, 24%, 23%, 23% |
| B3 r1 | 73,420 | 203,503 | 36% | 64% | 78%, 37%, 27%, 25% |
| B3 r2 | 52,502 | 245,399 | 21% | 79% | 23%, 21%, 21%, 21% |
| B4 r1 | 76,160 | 215,284 | 35% | 65% | 71%, 35%, 28%, 24% |
| B4 r2 | 52,897 | 247,046 | 21% | 79% | 22%, 22%, 21%, 21% |

## 2. Crossings in training (estimate)

Training does not record which task came before a failure, so this is an estimate: later attempts times the share of task pairs that are a crossing, assuming LEFT and RIGHT finish as often as other tasks. With 20% STATIC draws a pair is a crossing with probability 2 × (0.8/6)² = 3.6%; without STATIC, 2 × (1/6)² = 5.6%.

| Runs | Later attempts per run | Crossing share of pairs | Crossings per run (estimate) |
|---|---:|---:|---:|
| TW1: Marcos, random tasks from scratch (4M) | 51,096 | 5.6% | 2,839 |
| TW3: Marcos's latest (TW2 + 3M) | 58,309 | 3.6% | 2,073 |
| B1 his | 47,999 | 3.6% | 1,707 |
| B1 ours | 9,070 | 3.6% | 322 |
| B2 r1 | 17,333 | 3.6% | 616 |
| B2 r2 | 38,157 | 3.6% | 1,357 |
| B3 r1 | 26,017 | 3.6% | 925 |
| B3 r2 | 38,579 | 3.6% | 1,372 |
| B4 r1 | 27,825 | 3.6% | 989 |
| B4 r2 | 38,830 | 3.6% | 1,381 |

## 3. Crossings at monitoring checkpoints

Natural starts, monitoring episodes 10,000–10,099, deterministic actions, all runs of a group pooled: succeeded / attempted (crashed).

| Runs | Checkpoints |
|---|---|
| TW1: Marcos, random tasks from scratch (4M) | 0.25M 0/0 (0); 0.50M 0/0 (0); 0.76M 0/0 (0); 1.01M 0/3 (3); 1.26M 0/3 (3); 1.51M 0/3 (3); 1.76M 0/4 (4); 2.02M 0/6 (6); 2.27M 0/8 (8); 2.52M 0/9 (9); 2.77M 0/9 (9); 3.02M 0/9 (9); 3.28M 0/10 (10); 3.53M 0/11 (11); 3.78M 0/11 (11) |
| TW3: Marcos's latest (TW2 + 3M) | 0.25M 0/10 (10); 0.50M 0/8 (8); 0.76M 0/3 (3); 1.01M 0/8 (8); 1.26M 0/7 (7); 1.51M 0/9 (9); 1.76M 0/5 (5); 2.02M 0/11 (11); 2.27M 0/8 (8); 2.52M 0/13 (13); 2.77M 0/11 (11) |
| B1 his | 0.25M 0/3 (1); 0.50M 0/0 (0); 0.76M 0/0 (0); 1.01M 0/3 (3); 1.26M 0/3 (3); 1.51M 1/6 (5); 1.76M 0/9 (9); 2.02M 3/18 (14); 2.27M 5/28 (23); 2.52M 0/28 (27); 2.77M 4/33 (27); 3.02M 1/33 (32); 3.28M 1/39 (38); 3.53M 0/39 (39); 3.78M 0/44 (44) |
| B1 ours | 0.25M 0/0 (0); 0.50M 0/0 (0); 0.76M 0/0 (0); 1.01M 0/0 (0); 1.26M 0/0 (0); 1.51M 0/0 (0); 1.76M 0/0 (0); 2.02M 0/0 (0); 2.27M 0/2 (0); 2.52M 0/5 (1); 2.77M 0/6 (2); 3.02M 0/5 (2); 3.28M 0/8 (3); 3.53M 0/10 (5); 3.78M 0/9 (4) |
| B2 r1 | 0.25M 0/1 (1); 0.50M 0/2 (2); 0.76M 1/3 (2); 1.01M 0/4 (4); 1.26M 0/25 (25); 1.51M 4/39 (34); 1.76M 0/50 (50) |
| B2 r2 | 0.25M 0/51 (51); 0.50M 0/52 (52); 0.76M 0/50 (50); 1.01M 0/60 (60); 1.26M 0/59 (59); 1.51M 2/59 (57); 1.76M 0/66 (66) |
| B3 r1 | 0.25M 1/4 (3); 0.50M 0/4 (4); 0.76M 3/12 (9); 1.01M 0/43 (43); 1.26M 0/53 (53); 1.51M 0/54 (54); 1.76M 0/58 (58) |
| B3 r2 | 0.25M 0/62 (62); 0.50M 0/64 (64); 0.76M 0/61 (61); 1.01M 0/53 (53); 1.26M 0/60 (60); 1.51M 0/68 (68); 1.76M 0/61 (61) |
| B4 r1 | 0.25M 0/2 (2); 0.50M 0/2 (2); 0.76M 3/18 (14); 1.01M 1/50 (49); 1.26M 0/58 (58); 1.51M 0/64 (64); 1.76M 0/59 (59) |
| B4 r2 | 0.25M 0/65 (65); 0.50M 0/63 (63); 0.76M 0/65 (65); 1.01M 0/59 (59); 1.26M 0/61 (61); 1.51M 0/59 (59); 1.76M 0/64 (64) |

## 4. Six-task lists that hold the hard transitions (exact)

Every one of the 7⁶ lists weighted by its probability; each draw is STATIC with the given probability, else one of the six dynamic tasks uniformly.

| STATIC share | A crossing | BACK right after LEFT or RIGHT | Either | All six at most, if crossings always fail |
|---:|---:|---:|---:|---:|
| 20% | 15.4% | 17.0% | 29.5% | 84.6% |
| 0% | 22.9% | 25.9% | 42.8% | 77.1% |
