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

## Results (2026-12-14)

All 20 runs trained to 1.5M decisions (status "trained") and were tested on the same 200 episodes. Full table with
sampled actions: `table.md`; per-episode rows: `test/`.

Success, deterministic actions, mean over 5 seeds (per seed 31, 131, 231, 331, 431):

| Reward \ PPO | base PPO | RLlib PPO |
|---|---|---|
| Marcos's | **85%** (87, 93, 72, 88, 84) | **100%** (100 on every seed) |
| Henry's | **12%** (0, 22, 0, 16, 20) | **67%** (0, 92, 100, 66, 76) |

| One change, paired by seed | Mean [seed range] |
|---|---|
| Henry's minus Marcos's reward, base PPO | -73 points [-87, -64] |
| Henry's minus Marcos's reward, RLlib PPO | -33 points [-100, 0] |
| RLlib minus base PPO, Marcos's reward | +15 points [+7, +29] |
| RLlib minus base PPO, Henry's reward | +55 points [0, +100] |

Failures are almost all timeouts, not crashes (Henry's reward: 0-42 crashes per 200 episodes; Marcos's under RLlib:
0 crashes and 0 timeouts on every seed).

### Predictions, checked

1. Right: under base PPO Marcos's reward wins clearly on all 5 seeds.
2. Wrong: under RLlib PPO the gap shrinks (from 73 to 33 points) but does not close or reverse. Henry's reward ties
   on one seed (231) and loses on the other four.
3. Right: RLlib helps Henry's reward far more (+55) than Marcos's (+15).

### Checked for setting errors

- `henry_mdppo_seed31` (0%) and `henry_scratch_seed31`/`231` (0%) are not bugs. They never reach a goal in training:
  from about 0.4M decisions every training episode runs the full 300 decisions with return -1.2 (300 x -0.004), the
  value function fits that exactly (explained variance 0.99), entropy keeps falling, and every monitoring check is
  0 success, 0 crash. Henry's reward pays nothing between "crash" and "goal", so a policy that never finds a goal gets
  no signal toward one. This is the exploration failure the success-first stage was added for in Track B.
- A property of Henry's reward found while checking: a timeout costs -1.2, but crashing at once costs about -1.0, so
  on this 30 s task crashing early pays more than driving safely until the time runs out. No run learned to crash on purpose
  (crashes are 0-7 per 200 episodes except henry_scratch seed 431 with 42), but the ordering is wrong for a driving reward and should be fixed or justified before Henry's
  reward is used further (for example a time cost that cannot exceed the crash cost, or a timeout cost).

### What this says

- The disagreement between Marcos's and Henry's results is partly the PPO settings: base PPO almost silences
  Henry's reward (12%), RLlib PPO brings it to 67%.
- But on this task, with these settings and no curriculum, Marcos's reward is better and more reliable (100% on
  every seed vs 0-100%). Henry's reward fails by never finding the goal, not by crashing.
- This does not test generalisation to harder settings, which was Henry's claim. Next: whether a success-first
  stage fixes the exploration failure (one change: henry_mdppo with vs without it), and then both rewards on
  `traffic_tasks`.
