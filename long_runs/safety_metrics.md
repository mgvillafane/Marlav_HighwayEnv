### 10M, test `main`

| Metric | Henry | Marcos | Henry better on |
|---|---|---|---|
| tasks_per_episode | 6.565 | 6.836 | 0/5 seeds |
| success_per_task | 0.927 | 0.935 | 0/5 seeds |
| crash_per_task | 0.039 | 0.049 | 5/5 seeds |
| timeout_per_task | 0.034 | 0.016 | 0/5 seeds |
| success_minus_crash_per_task | 0.887 | 0.886 | 3/5 seeds |
| tasks_per_crash | 23.572 | 19.151 | 5/5 seeds |
| crash_per_minute | 0.373 | 0.485 | 5/5 seeds |

### 10M, test `dense`

| Metric | Henry | Marcos | Henry better on |
|---|---|---|---|
| tasks_per_episode | 6.330 | 6.635 | 1/5 seeds |
| success_per_task | 0.919 | 0.926 | 1/5 seeds |
| crash_per_task | 0.052 | 0.062 | 4/5 seeds |
| timeout_per_task | 0.030 | 0.013 | 0/5 seeds |
| success_minus_crash_per_task | 0.867 | 0.864 | 3/5 seeds |
| tasks_per_crash | 17.902 | 15.184 | 4/5 seeds |
| crash_per_minute | 0.489 | 0.607 | 4/5 seeds |

### 4M, test `main`

| Metric | Henry | Marcos | Henry better on |
|---|---|---|---|
| tasks_per_episode | 5.933 | 6.266 | 1/5 seeds |
| success_per_task | 0.906 | 0.917 | 1/5 seeds |
| crash_per_task | 0.054 | 0.061 | 4/5 seeds |
| timeout_per_task | 0.041 | 0.022 | 1/5 seeds |
| success_minus_crash_per_task | 0.852 | 0.856 | 3/5 seeds |
| tasks_per_crash | 17.412 | 15.470 | 4/5 seeds |
| crash_per_minute | 0.479 | 0.555 | 4/5 seeds |

### 4M, test `dense`

| Metric | Henry | Marcos | Henry better on |
|---|---|---|---|
| tasks_per_episode | 5.532 | 5.776 | 2/5 seeds |
| success_per_task | 0.889 | 0.900 | 2/5 seeds |
| crash_per_task | 0.076 | 0.084 | 3/5 seeds |
| timeout_per_task | 0.035 | 0.017 | 0/5 seeds |
| success_minus_crash_per_task | 0.813 | 0.816 | 3/5 seeds |
| tasks_per_crash | 12.017 | 10.960 | 3/5 seeds |
| crash_per_minute | 0.682 | 0.774 | 3/5 seeds |

Henry's 10M timeouts, what Marcos's model did on the identical task (main): {'different task': 154, 'timeout': 46, 'crash': 53, 'done': 107}
