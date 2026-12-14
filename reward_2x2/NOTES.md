# Reward x PPO settings (agreed by Henry 2026-12-13; written before the runs)

**Question.** Marcos's one-goal cross-check says his reward learns and Henry's does not (base 93/100, mdppo 100/100,
henry_scratch 5/100, each one training seed). Henry's Track B says the simple reward generalises better. The two used
different PPO settings. Is the disagreement the reward, the PPO settings, or both together?

**Design.** 2 x 2 on the cross-check's one-goal task (FRONT, BACK, LEFT, RIGHT; one car; 30 s). See `design.py`.

| Reward \ PPO | base PPO (SB3: lr 1e-4, 5 passes, clip 0.2, grad clip 0.5, 4 envs) | RLlib PPO (MDPPO, 5 envs) |
|---|---|---|
| Marcos's (+-50 goal/crash, shaping terms) | `base` | `mdppo` |
| Henry's (+1 goal, -1 crash, -0.004 per decision) | `henry_scratch` | `henry_mdppo` (new) |

- Every cell is trained fresh by `crosscheck.train` (none reused), 1.5M decisions, training seeds 31, 131, 231, 331,
  431. Henry's reward from scratch, no curriculum (that is a separate, later question).
- Test: 200 episodes (50 per goal) on seeds 160,000-160,199, used once; deterministic (main) and sampled actions.
- Measure: success rate; also crash and timeout. Each effect is a difference paired by training seed, reported as
  mean and range over the 5 seeds.

**Reading.** Two effects decide it:
- Reward effect within each PPO column (Henry's minus Marcos's).
- PPO effect within each reward row (RLlib minus base).
If the reward effect changes sign between the columns, the contradiction comes from the PPO settings.

**Predictions.**
1. Under base PPO, Marcos's reward wins clearly (the cross-check's 93 vs 5, now with 5 seeds).
2. Under RLlib PPO, the gap shrinks to within 10 points or reverses: base PPO's 0.5 gradient clip and 0.5 value weight
   suit +-50 returns, and RLlib's settings let a +-1 reward learn.
3. RLlib helps Henry's reward much more than Marcos's.

**Limit.** This is one task, in the setting where Marcos's reward was designed. Henry's claim is about generalising to
harder settings; that is tested next on `traffic_tasks`, with the PPO settings the confirmation round keeps.
