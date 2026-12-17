### Test `main` (5 seeds)

| Arm | Tasks per episode (of 10) | Per seed | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|---|
| henry | 5.93 | [5.6, 7.11, 5.21, 6.34, 5.41] | 5.4% | 25.6% | 0.27 |
| henry_timeout | 5.77 | [6.31, 6.05, 5.88, 5.45, 5.16] | 5.3% | 29.1% | 0.41 |
| marcos (reference) | 6.27 | [5.96, 6.62, 5.39, 6.7, 6.66] | 6.1% | 14.6% | 0.58 |

henry_timeout minus henry, paired by seed: -0.16 tasks [-1.06, +0.70], per seed [0.7, -1.06, 0.67, -0.88, -0.25]

henry_timeout minus marcos (reference), paired by seed: -0.50 tasks [-1.50, +0.49], per seed [0.34, -0.57, 0.49, -1.25, -1.5]

### Test `dense` (5 seeds)

| Arm | Tasks per episode (of 10) | Per seed | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|---|
| henry | 5.53 | [5.78, 6.2, 4.81, 5.88, 4.99] | 7.6% | 21.1% | 0.31 |
| henry_timeout | 5.51 | [6.47, 5.41, 5.49, 4.89, 5.29] | 7.0% | 23.7% | 0.40 |
| marcos (reference) | 5.78 | [5.16, 6.16, 5.34, 6.08, 6.15] | 8.4% | 10.5% | 0.51 |

henry_timeout minus henry, paired by seed: -0.02 tasks [-0.99, +0.69], per seed [0.69, -0.79, 0.68, -0.99, 0.3]

henry_timeout minus marcos (reference), paired by seed: -0.27 tasks [-1.19, +1.31], per seed [1.31, -0.74, 0.15, -1.19, -0.86]

