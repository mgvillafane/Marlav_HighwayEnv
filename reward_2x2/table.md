### Deterministic actions

| Reward \ PPO | base PPO | RLlib PPO |
|---|---|---|
| Marcos's | **85%** (87%, 93%, 72%, 88%, 84%) | **100%** (100%, 100%, 100%, 100%, 100%) |
| Henry's | **12%** (0%, 22%, 0%, 16%, 20%) | **67%** (0%, 92%, 100%, 66%, 76%) |

| One change | Success difference, mean [seed range] |
|---|---|
| Henry's reward minus Marcos's, under base PPO | -73% [-87%, -64%] (5 seeds) |
| Henry's reward minus Marcos's, under RLlib PPO | -33% [-100%, +0%] (5 seeds) |
| RLlib minus base PPO, with Marcos's reward | +15% [+7%, +29%] (5 seeds) |
| RLlib minus base PPO, with Henry's reward | +55% [+0%, +100%] (5 seeds) |

### Sampled actions

| Reward \ PPO | base PPO | RLlib PPO |
|---|---|---|
| Marcos's | **90%** (92%, 93%, 84%, 88%, 92%) | **100%** (100%, 100%, 100%, 100%, 100%) |
| Henry's | **12%** (0%, 22%, 0%, 20%, 21%) | **72%** (0%, 93%, 100%, 68%, 100%) |

| One change | Success difference, mean [seed range] |
|---|---|
| Henry's reward minus Marcos's, under base PPO | -77% [-92%, -68%] (5 seeds) |
| Henry's reward minus Marcos's, under RLlib PPO | -28% [-100%, -1%] (5 seeds) |
| RLlib minus base PPO, with Marcos's reward | +10% [+7%, +16%] (5 seeds) |
| RLlib minus base PPO, with Henry's reward | +60% [+0%, +100%] (5 seeds) |
