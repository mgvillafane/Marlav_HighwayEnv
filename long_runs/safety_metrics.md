### 10M sampled, test `main`

| Metric | Henry | Marcos | Henry better on | Henry minus Marcos per seed |
|---|---|---|---|---|
| tasks_per_episode | 7.189 | 7.155 | 2/5 seeds | [-0.31, -0.233, 0.0, 0.58, 0.133] |
| success_per_task | 0.944 | 0.942 | 3/5 seeds | [-0.005, -0.001, 0.002, 0.013, 0.003] |
| crash_per_task | 0.054 | 0.057 | 3/5 seeds | [0.005, 0.001, -0.002, -0.014, -0.004] |
| timeout_per_task | 0.001 | 0.001 | 0/5 seeds | [0.0, 0.0, 0.0, 0.001, 0.0] |
| success_minus_crash_per_task | 0.890 | 0.885 | 3/5 seeds | [-0.01, -0.003, 0.003, 0.027, 0.007] |
| tasks_per_crash | 17.595 | 16.597 | 3/5 seeds | [-1.407, -0.423, 0.483, 4.925, 1.41] |
| crash_per_minute | 0.599 | 0.625 | 3/5 seeds | [0.069, 0.027, -0.02, -0.169, -0.035] |

### 10M, test `main`

| Metric | Henry | Marcos | Henry better on | Henry minus Marcos per seed |
|---|---|---|---|---|
| tasks_per_episode | 6.565 | 6.836 | 0/5 seeds | [-0.15, -0.167, -0.68, -0.197, -0.163] |
| success_per_task | 0.927 | 0.935 | 0/5 seeds | [-0.006, -0.005, -0.019, -0.008, -0.003] |
| crash_per_task | 0.039 | 0.049 | 5/5 seeds | [-0.013, -0.003, -0.005, -0.014, -0.014] |
| timeout_per_task | 0.034 | 0.016 | 0/5 seeds | [0.02, 0.008, 0.024, 0.022, 0.017] |
| success_minus_crash_per_task | 0.887 | 0.886 | 3/5 seeds | [0.007, -0.002, -0.015, 0.006, 0.01] |
| tasks_per_crash | 23.572 | 19.151 | 5/5 seeds | [5.793, 1.426, 1.713, 6.879, 6.296] |
| crash_per_minute | 0.373 | 0.485 | 5/5 seeds | [-0.165, -0.039, -0.067, -0.147, -0.141] |

### 10M, test `dense`

| Metric | Henry | Marcos | Henry better on | Henry minus Marcos per seed |
|---|---|---|---|---|
| tasks_per_episode | 6.330 | 6.635 | 1/5 seeds | [-0.133, -0.407, -1.02, -0.08, 0.113] |
| success_per_task | 0.919 | 0.926 | 1/5 seeds | [-0.001, -0.01, -0.024, -0.006, 0.005] |
| crash_per_task | 0.052 | 0.062 | 4/5 seeds | [-0.014, 0.002, -0.002, -0.016, -0.021] |
| timeout_per_task | 0.030 | 0.013 | 0/5 seeds | [0.014, 0.007, 0.026, 0.021, 0.016] |
| success_minus_crash_per_task | 0.867 | 0.864 | 3/5 seeds | [0.013, -0.012, -0.022, 0.01, 0.026] |
| tasks_per_crash | 17.902 | 15.184 | 4/5 seeds | [4.053, -0.884, 0.176, 5.182, 5.064] |
| crash_per_minute | 0.489 | 0.607 | 4/5 seeds | [-0.171, 0.005, -0.049, -0.165, -0.213] |

### 4M, test `main`

| Metric | Henry | Marcos | Henry better on | Henry minus Marcos per seed |
|---|---|---|---|---|
| tasks_per_episode | 5.933 | 6.266 | 1/5 seeds | [-0.36, 0.49, -0.18, -0.367, -1.25] |
| success_per_task | 0.906 | 0.917 | 1/5 seeds | [-0.015, 0.014, -0.004, -0.01, -0.041] |
| crash_per_task | 0.054 | 0.061 | 4/5 seeds | [-0.021, -0.013, -0.008, -0.003, 0.008] |
| timeout_per_task | 0.041 | 0.022 | 1/5 seeds | [0.036, -0.001, 0.012, 0.013, 0.033] |
| success_minus_crash_per_task | 0.852 | 0.856 | 3/5 seeds | [0.005, 0.027, 0.004, -0.008, -0.049] |
| tasks_per_crash | 17.412 | 15.470 | 4/5 seeds | [4.472, 5.762, 1.516, 0.841, -2.883] |
| crash_per_minute | 0.479 | 0.555 | 4/5 seeds | [-0.236, -0.12, -0.04, -0.031, 0.046] |

### 4M, test `dense`

| Metric | Henry | Marcos | Henry better on | Henry minus Marcos per seed |
|---|---|---|---|---|
| tasks_per_episode | 5.532 | 5.776 | 2/5 seeds | [0.623, 0.047, -0.527, -0.2, -1.163] |
| success_per_task | 0.889 | 0.900 | 2/5 seeds | [0.016, 0.003, -0.023, -0.006, -0.043] |
| crash_per_task | 0.076 | 0.084 | 3/5 seeds | [-0.038, -0.01, 0.0, -0.007, 0.017] |
| timeout_per_task | 0.035 | 0.017 | 0/5 seeds | [0.022, 0.007, 0.022, 0.013, 0.027] |
| success_minus_crash_per_task | 0.813 | 0.816 | 3/5 seeds | [0.054, 0.013, -0.023, 0.001, -0.06] |
| tasks_per_crash | 12.017 | 10.960 | 3/5 seeds | [5.407, 1.677, -0.272, 1.266, -2.793] |
| crash_per_minute | 0.682 | 0.774 | 3/5 seeds | [-0.398, -0.116, 0.046, -0.11, 0.117] |

Henry's 10M timeouts, what Marcos's model did on the identical task (main): {'different task': 154, 'timeout': 46, 'crash': 53, 'done': 107}
