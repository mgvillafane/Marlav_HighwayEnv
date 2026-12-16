### reward_at_10m: Henry's reward instead of Marcos's (test `main`, 5 seeds)

| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|
| marcos_10m | 6.84 | 4.9% | 11.5% | 0.27 |
| henry_10m | 6.56 | 3.9% | 24.0% | 0.23 |

henry_10m minus marcos_10m, paired by seed: -0.27 tasks [-0.68, -0.15], per seed [-0.15, -0.17, -0.68, -0.2, -0.16]

### reward_at_10m: Henry's reward instead of Marcos's (test `dense`, 5 seeds)

| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|
| marcos_10m | 6.64 | 6.2% | 8.9% | 0.22 |
| henry_10m | 6.33 | 5.2% | 20.5% | 0.23 |

henry_10m minus marcos_10m, paired by seed: -0.31 tasks [-1.02, +0.11], per seed [-0.13, -0.41, -1.02, -0.08, 0.11]

### curriculum: success-only reward for the first 5M decisions (test `main`, 5 seeds)

| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|
| henry_10m | 6.56 | 3.9% | 24.0% | 0.23 |
| henry_curriculum_10m | 6.72 | 5.2% | 12.7% | 0.18 |

henry_curriculum_10m minus henry_10m, paired by seed: +0.16 tasks [-0.12, +0.46], per seed [0.46, -0.12, 0.18, 0.22, 0.06]

### curriculum: success-only reward for the first 5M decisions (test `dense`, 5 seeds)

| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|
| henry_10m | 6.33 | 5.2% | 20.5% | 0.23 |
| henry_curriculum_10m | 6.20 | 7.1% | 10.1% | 0.14 |

henry_curriculum_10m minus henry_10m, paired by seed: -0.13 tasks [-0.39, +0.03], per seed [0.03, -0.06, -0.39, -0.02, -0.23]

### hints_at_10m: the 6 hand-made hint inputs set to zero (test `main`, 5 seeds)

| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|
| marcos_10m | 6.84 | 4.9% | 11.5% | 0.27 |
| no_hints_10m | 6.40 | 4.2% | 24.6% | 0.28 |

no_hints_10m minus marcos_10m, paired by seed: -0.43 tasks [-0.88, -0.20], per seed [-0.24, -0.31, -0.88, -0.52, -0.2]

### hints_at_10m: the 6 hand-made hint inputs set to zero (test `dense`, 5 seeds)

| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|
| marcos_10m | 6.64 | 6.2% | 8.9% | 0.22 |
| no_hints_10m | 6.20 | 5.7% | 19.2% | 0.22 |

no_hints_10m minus marcos_10m, paired by seed: -0.43 tasks [-1.25, +0.06], per seed [0.04, -0.47, -1.25, -0.54, 0.06]

### hints_at_4m: the 6 hand-made hint inputs set to zero (4M checkpoint) (test `main`, 5 seeds)

| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|
| control_4m | 6.27 | 6.1% | 14.6% | 0.58 |
| no_hints_10m@4m | 5.88 | 4.8% | 29.5% | 0.40 |

no_hints_10m@4m minus control_4m, paired by seed: -0.39 tasks [-1.02, +0.49], per seed [-0.06, -0.49, 0.49, -1.02, -0.86]

### hints_at_4m: the 6 hand-made hint inputs set to zero (4M checkpoint) (test `dense`, 5 seeds)

| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |
|---|---|---|---|---|
| control_4m | 5.78 | 8.4% | 10.5% | 0.51 |
| no_hints_10m@4m | 5.58 | 6.8% | 24.3% | 0.38 |

no_hints_10m@4m minus control_4m, paired by seed: -0.19 tasks [-1.12, +0.48], per seed [0.43, -0.54, 0.48, -1.12, -0.21]
