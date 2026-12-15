# Henry's reward vs the traffic_tasks reward on the multi-car task (agreed by Henry 2026-12-13/14; written before the runs)

**Question.** Does Henry's simple reward learn and generalise better than Marcos's design in the multi-car setting
(3-8 IDM cars, tasks one after another, 20% static / 80% dynamic), under MDPPO?

**One change: the reward.** Control = the confirmation round's `pc_mdppo_seed<s>`; new arm = `pr_henry_seed<s>`.
Same code, MDPPO settings, 5 environments, seeds 1007-1407, 4M decisions.

Exact per-decision rewards (`traffic_tasks/reward.py`, weights in `run.json` of every run):

| Term | Marcos's (traffic_tasks default) | Henry's |
|---|---|---|
| task finished | +1 | +1 |
| crash (ends the episode) | -1 | -1 |
| timeout (ends the episode) | -0.5 | 0 |
| broken rule | -0.3 | 0 |
| every decision | -0.001 | -0.004 |
| inside the goal | +0.02 | 0 |
| progress per metre toward the goal | +0.01 | 0 |
| crash risk (0..1) | -0.02 | 0 |

Checked on real steps (2026-12-14), not only in the code: 16,095 decisions driven by the scripted driver (230 tasks
finished, 10 timeouts) and 655 random decisions (5 crashes). The reward returned equals the formula on every
decision, gap 0, for both rewards, and nothing else is added. The single-goal 2x2's rewards were checked the same
way (Henry's: +1 goal, -1 crash, -0.004 per decision, 0 mismatches in 655 decisions).

Henry's reward is used exactly as before, including its flaw (on a long task a timeout can cost more than crashing
at once); fixing it would be a second change, tested separately if needed.

**Tests.** Every model, deterministic actions, at most 10 tasks per episode:
- `main`: 300 episodes, seeds 151,000-151,299, 3-8 cars as trained (the confirmation round's test episodes).
- `dense`: 300 episodes, seeds 152,000-152,299, always 8 cars: the hardest end of the 3-8 training range (correction 2026-12-15: earlier text said "never trained on", which is wrong; it is not a generalization test).
Measures: tasks per episode (primary), crash per attempted task, timeouts, broken rules per episode. Henry minus
Marcos paired by seed, mean and range.

**Predictions.**
1. On `main`, Henry's reward is lower or equal: the 2x2 showed it can fail to find goals (0% on 1 of 5 seeds).
   Multi-car episodes give it more chances to finish a task by chance, so the failure may be rarer here.
2. Henry's reward breaks more rules (it does not pay for them).
3. On `dense`, the gap between the two rewards is smaller than on `main` (Henry's generalisation claim). If Henry's
   reward is better on `dense` on most seeds, the claim holds here.

## Results (2026-12-15)

5 seeds per arm (1007-1407), 4M decisions, deterministic test. Checked: the two arms' run.json files differ only in the
reward weights (and the `iv` label). Full table in `table.md`.

| Test | Marcos tasks/ep | Henry tasks/ep | Henry - Marcos (paired, 95% CI) | Timeout M / H | Rule breaks/ep M / H | Crash per task M / H |
|---|---|---|---|---|---|---|
| main (3-8 cars) | 6.27 | 5.93 | -0.33 [-1.25, +0.49] | 14.6% / 25.6% | 0.58 / 0.27 | 6.1% / 5.4% |
| dense (8 cars) | 5.78 | 5.53 | -0.24 [-1.16, +0.62] | 10.5% / 21.1% | 0.51 / 0.31 | 8.4% / 7.6% |

Against the predictions:
1. Held, weakly: Henry is slightly lower on both tests, but the interval includes 0. No exploration failure this time
   (lowest Henry seed 5.21 tasks), unlike the single-goal 2x2.
2. Wrong: Henry's reward breaks about half as many rules, though it does not pay for them. Likely cause (not yet
   tested): Marcos's progress term (+0.01/m) pays for driving on, past STATIC points or out of the PASS lane early,
   which outweighs the -0.3 violation cost.
3. Not supported: the gap is about the same on dense (-0.24 vs -0.33).

Main difference in behaviour: Henry's reward times out about 11 points more often (no timeout cost, no progress pay),
Marcos's breaks more rules. Task score is a tie within noise. On the multi-car task the simple reward is not clearly
worse, unlike on the single-goal task (85 vs 12%, 100 vs 67%).

Learning curves (periodic check every 0.5M decisions, `monitoring_*.json`): Marcos's arm is still rising slowly at 4M
(about 6 to 7 tasks over the last 1.5M); Henry's starts far lower (0.5-1.7 at 0.5M) and is still rising steeply. So the
4M tie is a snapshot: both arms are under-trained, Henry's more so. A longer budget could change the comparison.
