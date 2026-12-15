### Test `main` (3-8 cars, as trained; 5 seeds)

| Reward | Tasks per episode (of 10) | Per seed | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|---|
| marcos | 6.27 | [5.96, 6.62, 5.39, 6.7, 6.66] | 6.1% | 14.6% | 0.58 |
| henry | 5.93 | [5.6, 7.11, 5.21, 6.34, 5.41] | 5.4% | 25.6% | 0.27 |

Henry minus Marcos, paired by seed: -0.33 tasks [-1.25, +0.49]

### Test `dense` ({'cars': [8, 8]}; 5 seeds)

| Reward | Tasks per episode (of 10) | Per seed | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|---|
| marcos | 5.78 | [5.16, 6.16, 5.34, 6.08, 6.15] | 8.4% | 10.5% | 0.51 |
| henry | 5.53 | [5.78, 6.2, 4.81, 5.88, 4.99] | 7.6% | 21.1% | 0.31 |

Henry minus Marcos, paired by seed: -0.24 tasks [-1.16, +0.62]
