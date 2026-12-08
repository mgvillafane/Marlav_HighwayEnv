# Track B experiment notes

A running record of Track B on the shared baseline. Every comparison states its one change, its bar and its
prediction before it runs. Every decision gets a line in the [decision log](#decision-log).

**Status (2026-12-07, 17:15).** B4 is finished and not adopted: placing round 1's practice starts where a task ends
did not meet its bar, so B3 stays Track B's recipe ([results](#b4-results)).
- All six tasks on 300 fresh episodes (43,000–43,299): B4 53.4%, B3 56.3% (−2.9 points [−9.0, +3.2], 2 of 5 seeds
  ahead), Marcos's reward 13.2%.
- Neither hand-over moved. Crossing LEFT↔RIGHT: 0 of 249 (B3: 0 of 261). BACK from beside the car still works on
  exactly one side per seed.
- Sampled actions do not rescue the crossing either (0 of 7,030 tries over all 15 models, all crashes), unlike the
  MetaDrive runs. At the switch the policy puts 64–90% of its probability on changing lane toward the target, into
  the car.
- B4 learns faster in round 1 (monitoring 49% against 41%) but ends level after round 2 (57% against 58%).
- **Proposed next (B5, needs approval):** practise the failing hand-overs directly ([below](#b4-results)).

B3 (2026-12-06, 00:45): B3 is finished. Practice starts in round 1 beat B2 and are adopted into Track B's recipe.
- All six tasks on 300 fresh episodes (42,000–42,299): 60.0% against 40.1% for B2 (+19.9 points [+4.6, +35.2], 4 of 5 seeds ahead) and 18.4% for Marcos's reward.
- Every seed now drops back for BACK after FRONT and PASS tasks (B2: 2 of 5). BACK per attempt rose from 55% to 89%.
- The largest remaining failure is the hand-over from beside the car. When LEFT or RIGHT finishes and the next target lies across the car's lane, every policy we have trained steers into the car, Marcos's included. Crossing to the other side failed on all 433 test attempts. In B3, BACK from beside works on one side per seed. Both are feasible (scripted driver), so they are policy failures.
- B4 approved and designed on 2026-12-07: practice starts where a task ends ([section below](#b4-practice-starts-where-a-task-ends)).

B2 (2026-12-05, 12:30): our reward trained success first beat Marcos's (36.7% against 15.8%) and was adopted as Track B's reward.

B1 (2026-12-05, 02:40): our reward from scratch lost, 0.6% against 16.5%; it collapsed into waiting. Not adopted.

## Rules (from `SHARED_BASELINE.md`, plus the reach study's habits)

- One changed setting per comparison, recorded in `run.json` as `iv`, `iv_value` and `control_run`.
- 5 training seeds per arm, the same 5 in every arm: 7, 107, 207, 307, 407.
  - Spaced by 100 because each run's 4 workers use seed … seed+3.
  - Results are reported as paired differences with a 95% interval (`baseline_dynamic_reach.grid.paired`).
- Monitoring every 250k steps on 10,000–10,099. It is used for curves only, never as the result.
- Final test: 300 deterministic episodes on a fresh range, final checkpoint, used once and entered in the seed registry.
- Stop for review after each comparison, with one proposed next change.

## B1: our reward function on Marcos's setting

**Why.** The read-only checks of 2026-12-04 found three problems with the current reward (`SHARED_BASELINE.md`, 4.1–4.3):
- At ±50 the gradient clip cuts updates about 1000×.
- Shaping is a third of the return.
- Crash episodes net +181.

The user asked to test our reward function **as a whole, directly on Marcos's setting and scenario**, rather than rescaling and editing his reward piece by piece.

**Our reward function** is the reach study's adopted `c1w0t4`. It is read from the recorded `F3_c1w0t4_n256_h10` runs: goal 50, collision 50, time 0.2, all other terms 0, scale 0.02. That gives:
- +1 per completed task;
- −1 for a crash;
- −0.004 per decision.

Our function has no route term. A PASS route violation ends the episode as a failure, so it gets the crash value, −1. This is Marcos's −50 under the same ×0.02 rule.

**Design.**

| | |
|---|---|
| IV | `environment.reward_weights`: `his` → `ours` (the table in [`README.md`](README.md)) |
| Control | `his`: Marcos's reward exactly, plus his route penalty of 50 |
| Everything else | Marcos's from-scratch setting (`task_wrapper/launch_random_scratch_training.ps1`), with the mixed scenario of decision 2.1 (`task_wrapper/mixed_tasks.json`):<br>- environment from `models/ppo_pass_simple_continue_seed7_2m.json`;<br>- `--hyperparameters conservative`: lr 3e-5 → 1e-5, n_steps 1000 × 4 envs, batch 500, 3 epochs, clip 0.1, target_kl 0.01, gamma 0.99, ent 0.01, 256×256, dropout 0;<br>- 4M steps, from scratch;<br>- his environment code, including task timeouts returned as `truncated` (4.2 is a separate fix). |
| Seeds | 7, 107, 207, 307, 407, paired |
| Primary measure | All-six success on 300 test episodes, seeds 40,000–40,299, final checkpoint, deterministic. Paired difference `ours − his`. |
| Secondary measures | Collision and timeout rates; per-task success (PASS especially); static against dynamic; mean tasks completed; learning curves; `train/approx_kl` (does `his` stay throttled?) |
| Runs | `trackb_b1_his_seed{N}`, `trackb_b1_ours_seed{N}` |

**Why from scratch.** It tests the reward function itself. A fine-tune would start from a policy and a ±50 critic that were shaped by his reward.

**Predictions** (written before the run):
1. **`his`** reaches roughly 15–25% all-six at 4M steps. His random-task scratch run reached 14.7%, and 20% of mixed draws are STATIC goals, which are easier (85–94% per attempt in his runs).
2. **`ours`** learns faster early, because its updates are not throttled. Its weakest tasks are PASS LEFT/RIGHT, which have lost their route guidance.
3. **Risk:** the reach study's B1 collapse. In that study, a crash cost equal to the goal, trained from scratch, taught the policy to give up (100% timeouts). The one-car scene makes crashes rarer than in 8-car traffic, so this is a risk, not the expectation.

**Bar.**
- **Adopt `ours` as Track B's reward** if the 95% interval of `ours − his` has its lower bound above −5 points. Reason: it has three terms instead of eight, no hand-made route guidance, and nothing task-specific, which is what a DFA-conditioned policy needs.
- **If `ours` is clearly worse** (the whole interval below 0): the guidance is doing real work. The next change is chosen from what fails, per task.

**Early stop.** At the 1M monitoring point, if every `ours` seed completes almost no tasks (mean below 0.5 tasks per episode) while `his` does, stop the `ours` runs and report. That is the B1 collapse, and its fix in the reach study was training order (success first, then the crash cost), not the reward.

**Cost.** 10 runs in parallel on 32 threads, estimated at 5–7 h, plus about 20 min of tests. Measured after launch: about 800 steps/s per run, so 4M steps take about 1.4 h plus monitoring.

**Check at 1M steps (01:18, rule not triggered, runs continue).**

Monitoring is 100 deterministic episodes on 10,000–10,099. Each cell reads *tasks completed per episode / all-six success / collision rate*. Training is the stochastic training episodes of the last 100k steps.

| Arm | Seed | Before | 252k | 504k | 756k | 1.008M | Training: tasks, success, collision, timeout |
|---|---:|---|---|---|---|---|---|
| his | 7 | 0.18/0%/3% | 0.56/0%/10% | 0.55/0%/6% | 0.72/0%/9% | 0.87/0%/8% | 1.75, 4.5%, 56%, 37% |
| his | 107 | 0.13/0%/20% | 0.39/0%/24% | 0.50/0%/4% | 0.91/0%/4% | 1.26/1%/7% | 1.91, 5.6%, 55%, 32% |
| his | 207 | 0.17/0%/29% | 0.37/0%/19% | 0.40/0%/3% | 0.72/0%/2% | 1.13/2%/7% | 2.06, 7.1%, 60%, 30% |
| his | 307 | 0.21/0%/1% | 0.54/0%/18% | 0.48/0%/3% | 0.83/0%/18% | 1.01/1%/17% | 1.72, 4.9%, 62%, 19% |
| his | 407 | 0.36/0%/15% | 0.31/0%/14% | 0.67/0%/0% | 0.78/0%/1% | 0.91/1%/6% | 2.04, 8.6%, 59%, 31% |
| ours | 7 | 0.18/0%/3% | 0.18/0%/0% | 0.25/0%/0% | 0.36/0%/1% | 0.44/0%/4% | 0.19, 0%, 1%, 94% |
| ours | 107 | 0.13/0%/20% | 0.34/0%/0% | 0.32/0%/1% | 0.29/0%/0% | 0.51/0%/2% | 0.19, 0%, 2%, 92% |
| ours | 207 | 0.17/0%/29% | 0.35/0%/0% | 0.34/0%/4% | 0.59/0%/5% | 0.54/0%/8% | 0.20, 0%, 1%, 94% |
| ours | 307 | 0.21/0%/1% | 0.05/0%/0% | 0.29/0%/2% | 0.43/0%/3% | 0.43/0%/4% | 0.29, 0%, 2%, 92% |
| ours | 407 | 0.36/0%/15% | 0.32/0%/0% | 0.52/0%/3% | 0.52/0%/2% | 0.52/0%/7% | 0.20, 0%, 2%, 93% |

- **The early-stop rule was not met, so the runs continue.** The rule was "every `ours` seed below 0.5 tasks per episode at the 1M monitoring point". Two seeds are below 0.5 (0.44, 0.43); three are just above (0.51, 0.54, 0.52).
- **`ours` shows the collapse signature in training.** It crashes in 1–2% of episodes, times out in 92–94%, and completes 0.2 tasks per episode, about the random-start level. It has learned to avoid crashes before learning to complete tasks, which is what the reach study's B1 did.
- **Its deterministic monitoring score is still rising** (0.2 → 0.5 tasks). Whether it escapes by 4M is the open question.
- **`his` already completes about 1 task per episode in monitoring** and about 2 per training episode, crashing in 55–62% of training episodes. No seed of either arm completes all six yet.
- Each run has about 3M steps left, roughly 1 h.

**Results (2026-12-05).** Every final model was tested once on 300 deterministic episodes, seeds 40,000–40,299.
- Full table: [`results/b1/comparison.md`](results/b1/comparison.md).
- Curves: [`results/b1/learning_curves.png`](results/b1/learning_curves.png).

| Measure | his | ours | ours − his (95% interval) | ours ahead |
|---|---:|---:|---|---:|
| **All six tasks completed** | **16.5%** | **0.6%** | **−15.9 points [−23.1, −8.8], p = 0.003** | 0/5 |
| Tasks completed per episode | 2.9 | 0.8 | −2.10 [−3.05, −1.15] | 0/5 |
| Collision | 31.3% | 13.7% | −17.6 [−30.8, −4.4] | |
| Timeout | 52.2% | 80.8% | +28.6 [+8.4, +48.8] | |
| PASS route violation | 0.0% | 4.9% | +4.9 [+3.3, +6.6] | |
| FRONT, per attempt | 73.1% | 4.8% | −68.3 [−85.2, −51.4] | 0/5 |
| STATIC, per attempt | 88.1% | 92.1% | +4.0 [−6.2, +14.2] | 3/5 |
| Dynamic goals, per attempt | 74.4% | 30.9% | −43.5 [−64.9, −22.0] | 0/5 |

Per seed, all six tasks (his / ours): 7: 18.3 / 0.3; 107: 23.7 / 0.3; 207: 17.3 / 0.0; 307: 9.0 / 1.0; 407: 14.3 / 1.3.

**Bar: not met.** The whole interval is below 0, so `ours` is not adopted. Something in Marcos's reward is doing real work.

**What happened.**
- **The predicted risk came true.** By 300k steps every `ours` run timed out in 90–92% of its training episodes and crashed in 0–1%. That is the reach study's B1 collapse.
  - With a crash costing as much as a task and no reward for approaching, a near-random policy finds waiting cheaper than trying.
  - Seeds 7, 107 and 207 stayed there to 4M (90–91% timeouts in the last 100k steps).
  - Seed 307 moved a little from about 2M (77% timeouts, 15% crashes).
  - Only seed 407 broke out, after about 3M steps (36% timeouts, 55% crashes in the last 100k).
- **Per task:**
  - `ours` does well on STATIC goals (92%), which need no car-relative manoeuvre, and is level on BACK.
  - It fails on FRONT (5% against 73%).
  - On LEFT, RIGHT and PASS each seed learns some sides and not others (per-seed differences range from −96 to +73 points).
- **Throttling is real but was not the bottleneck here.** Mean update KL was about 3.5e-5 for `his` against 2.5e-4 for `ours` (7×), yet `his` learned far more. Early in training, the dense shaping signal matters more than the step size.
- **Predictions:**
  1. Right: `his` reached 16.5% (predicted 15–25%).
  2. Wrong: `ours` did not learn faster early, and its weakest task was FRONT, not PASS.
  3. Came true: the collapse.

**What this does and does not show.** It shows that our reward *alone, from scratch* cannot learn this scenario in 4M steps, while his can. It does not show that shaping is needed in the final reward. In the reach study the same collapse was fixed by training order (B0 success-only, then B2 with the crash cost added: 53% against B1's 1%), and the adopted recipe also trains success-only first.

**Proposed next (B2, one IV; approved by the user 2026-12-05, design in the next section):** our reward with the reach study's training order.
- Round 1: 2M steps of success only (+1 per task, every cost 0).
- Round 2: 2M steps of `c1w0t4`, starting from round 1's policy.
- Same 4M total, same 5 seeds, test on a new fresh range.
- **Against B1's `ours`**, this changes one thing, the reward schedule, and tests whether order fixes the collapse.
- **Against `his`**, it tests our whole recipe against his.
- **Why this and not adding shaping:** the final reward stays task-agnostic (no route guidance), which is what a DFA-conditioned policy needs. It is also the fix that worked in the reach study; potential-based progress (B3) did not fix give-up there.

## B2: our reward, success first

**Why.** B1's `ours` collapsed into waiting by 300k steps: it learned that crashing costs as much as a task before it learned to finish tasks. In the reach study the same collapse was fixed by training order, not by changing the final reward (success only first, then the crash cost: 53% against 1%). The order says nothing about which task is being learned, so it carries over to any DFA unchanged, and the reward left at the end is the one we would keep. The user approved B2 on 2026-12-05 ("Yes, run B2").

**Design.**

| | |
|---|---|
| IV | Training order. B1 `ours`: `c1w0t4` from scratch for 4M steps. B2: success only for 2M steps, then `c1w0t4` for 2M steps from that policy. |
| Controls | B1's final models, reused unchanged: `ours` (the order question) and `his` (our whole recipe against his) |
| Round 1 | `trackb_b2_r1_seed{N}`: [`configs/success_only.json`](configs/success_only.json) (+1 per completed task; crash, time and route costs all 0). A crash or route violation still ends the episode, so it forfeits the remaining tasks. From scratch, 2M steps, learning rate 3e-5 → 2e-5. |
| Round 2 | `trackb_b2_r2_seed{N}`: [`configs/ours.json`](configs/ours.json) (B1's `ours`). Actor, critic and task embedding from round 1's final model; fresh optimizer; 2M steps, learning rate 2e-5 → 1e-5. |
| Everything else | As B1: Marcos's from-scratch PPO settings (`--hyperparameters conservative`), the mixed 20/80 scenario, 4 envs × 1000 steps, monitoring every 250k on 10,000–10,099, his environment code including the timeout bug (4.2). |
| Seeds | 7, 107, 207, 307, 407, paired with B1's runs of the same seed |
| Primary measure | All-six success on 300 fresh test episodes, seeds **41,000–41,299**, final checkpoint, deterministic. B2's 5 final models and B1's 10 final models are all tested on these same episodes, so each comparison is paired by seed and by episode. |
| Secondary measures | Collision and timeout rates, per-task success, static against dynamic, tasks completed, learning curves across both rounds, `train/approx_kl` |

**Why the learning rate is split at 2e-5.** Marcos's conservative schedule falls linearly from 3e-5 to 1e-5 over the run, so B1's 4M runs were at 2e-5 at 2M steps. Splitting the schedule there gives B2 exactly B1's learning rate at every step, so the order is the only change. The optimizer's running averages (Adam) restart at round 2. Marcos's continuation runs restart them too, and a changed reward cannot be resumed with the saved optimizer (`--resume-model` refuses it).

**Why B1's models are tested again.** B1's test range (40,000+) is spent. Comparing B2 on new episodes against B1 on the old ones would add episode-to-episode noise to a comparison paired by seed. Testing all 15 final models once on 41,000–41,299 keeps one fresh set for one decision.

**Code change.** `task_wrapper/train.py` now accepts `--config-from` together with `--init-model`: environment and PPO settings come from the JSON, weights from the model. `run.json` records both, and the lifetime step count comes from the model's own metadata. Before, `--config-from` worked only with `--from-scratch`, and a warm start always kept its source model's reward. Every earlier command line behaves as before.

**Predictions** (written before the run):
1. **Round 1 does not collapse.** At 2M steps, fewer than half of its training episodes end in a timeout (B1 `ours`: about 90%), because waiting earns nothing. It crashes far more than B1 `ours`: over half of its training episodes end in a crash.
2. **Round 2 lowers the crash rate** within its first 500k steps. Its risk is the reach study's FRONT give-up: a crash cost added to a policy that still crashes often on one task can make it stop trying that task.
3. **B2 beats B1 `ours`** on all-six, with the whole interval above 0, and completes more tasks per episode. **Against `his` it stays below**, at about 5–15% all-six, with FRONT its weakest dynamic task.
4. **Risk:** the timeout bug (4.2) treats a task timeout as if the episode went on. With no time cost in round 1, timing out then looks no worse than continuing, so round 1 may time out more than prediction 1 says.

**Bar.**
- **Order question (B2 − B1 `ours`):** success first fixes the collapse if the 95% interval has its lower bound above 0.
- **Whole recipe (B2 − `his`):** adopt our recipe (reward plus order) as Track B's reward if the lower bound is above −5 points, B1's bar.
- **If the order helps but B2 stays clearly below `his`:** the next change is chosen from what fails, per task. The leading candidate is a task curriculum (easier tasks first, the reach study's practice round), not shaping.

**No early stop.** The comparison is fixed at 4M steps. Round 1's state at 2M is reported when round 2 starts.

**Cost.** 5 runs at a time, two rounds of 2M steps: about 1.3 h, plus about 25 min to test 15 models.

**Training checks (written 11:35, before the final test).** All 10 runs finished with exit code 0. Round 1 ran 10:24–10:57 and round 2 10:56–11:28, about 1,050 steps/s per run.

Each cell reads *tasks completed / all six / collision / timeout*. Monitoring is 100 deterministic episodes on 10,000–10,099; it is used for curves only. Training is the stochastic training episodes of the last 100k steps. B2's 1M and 3M points are its 1.008M monitoring points in each round; B1's are 1.008M and 3.024M.

| Run | Seed | 1M | 2M (round switch) | 3M | 4M |
|---|---:|---|---|---|---|
| B2, monitoring | 7 | 0.46/0%/31%/49% | 3.17/22%/78%/0% | 3.30/22%/77%/1% | 3.46/29%/71%/0% |
| B2, monitoring | 107 | 1.87/2%/36%/62% | 3.33/24%/76%/0% | 3.30/24%/76%/0% | 3.27/22%/77%/1% |
| B2, monitoring | 207 | 0.88/0%/30%/70% | 2.44/10%/75%/15% | 2.96/14%/43%/43% | 4.33/43%/53%/4% |
| B2, monitoring | 307 | 1.66/5%/27%/48% | 3.64/30%/45%/25% | 4.08/46%/46%/8% | 4.53/56%/29%/15% |
| B2, monitoring | 407 | 1.36/1%/58%/41% | 3.21/21%/79%/0% | 3.63/29%/68%/3% | 3.17/22%/40%/38% |
| B2, training | 7 | 0.52/0%/48%/35% | 3.02/19%/80%/0% | 3.30/26%/74%/0% | 3.45/30%/69%/0% |
| B2, training | 107 | 1.10/1%/63%/16% | 3.29/23%/77%/0% | 3.47/29%/71%/0% | 3.55/29%/71%/0% |
| B2, training | 207 | 0.83/0%/44%/53% | 2.30/12%/84%/3% | 3.30/24%/74%/2% | 3.89/38%/61%/0% |
| B2, training | 307 | 0.97/1%/56%/28% | 3.78/36%/63%/1% | 4.06/44%/55%/1% | 4.41/55%/44%/1% |
| B2, training | 407 | 1.14/0%/67%/31% | 3.13/21%/78%/0% | 3.50/29%/70%/0% | 3.69/36%/64%/1% |
| B1 `ours`, monitoring, mean | | 0.49/0%/5%/90% | 0.48/0%/7%/87% | 0.67/0%/10%/85% | 0.84/0%/14%/80% |
| B1 `his`, monitoring, mean | | 1.04/1%/9%/90% | 1.82/5%/18%/77% | 2.46/10%/26%/64% | 2.78/13%/26%/60% |
| B1 `his`, training, mean | | 1.78/5%/58%/32% | 3.00/20%/71%/5% | 3.54/30%/66%/2% | 3.71/33%/63%/2% |

- **Round 1 did not collapse (prediction 1 right).** At 2M its training episodes timed out in 0–3% (B1 `ours`: 81–93%) and crashed in 63–84%. With nothing to lose by crashing, it drives at the goals. At 2M it already matched B1 `his` at the same step in training (12–36% all six against 16–23%), and its monitoring score was higher (21% against 5%).
- **Prediction 4's risk showed early, then passed.** At 1M round 1 still timed out in 16–53% of training episodes; by 2M almost never.
- **Round 2 lowered crashes, slowly (prediction 2 partly right).** Training crashes fell on every seed in round 2's first 500k steps, but only by 1–15 points (2M → 2.5M: 80→77, 77→68, 84→69, 63→62, 78→76). By 4M they were 44–71%, and all six rose on every seed (to 29–55%).
- **Possible give-up on seed 407.** Its deterministic timeouts rose from 0% to 38% in round 2 while its crashes fell from 79% to 40%: the trade the crash cost can buy. Its stochastic training episodes did not show it (1% timeouts). The per-task test results will tell which tasks it stopped attempting.
- **Deterministic `his` times out; deterministic B2 crashes.** B1 `his` scores 33% all six in its stochastic training episodes but 13% in deterministic monitoring, with 60% timeouts. B2's deterministic and stochastic scores are close (34% and 37% means at 4M). The final test is deterministic, so this gap will count.

**Results (2026-12-05, 12:00).** Every final model was tested once on 300 deterministic episodes, seeds 41,000–41,299: B2's 5 and B1's 10.
- Full tables: [`results/b2/comparison.md`](results/b2/comparison.md).
- Curves: [`results/b2/learning_curves.png`](results/b2/learning_curves.png).
- Where each arm fails, per task and by the task before BACK: [`results/b2/task_outcomes.json`](results/b2/task_outcomes.json), from [`checks/task_outcomes.py`](checks/task_outcomes.py).

| Measure | his (B1) | ours (B1) | **B2** | B2 − ours (B1) | B2 − his | B2 ahead of his |
|---|---:|---:|---:|---|---|---:|
| **All six tasks completed** | 15.8% | 0.3% | **36.7%** | **+36.5 [+24.2, +48.7], p 0.001** | **+20.9 [+3.6, +38.3], p 0.029** | 5/5 |
| Tasks completed per episode | 2.9 | 0.8 | 3.8 | +3.07 [+2.55, +3.59] | +0.89 [−0.01, +1.79] | 5/5 |
| Collision | 29.8% | 15.8% | 52.6% | +36.8 [+12.6, +61.0] | +22.8 [+8.7, +36.9] | |
| Timeout | 54.4% | 79.1% | 10.7% | −68.5 [−96.2, −40.7] | −43.7 [−58.1, −29.4] | |
| FRONT, per attempt | 74.4% | 4.0% | 92.0% | +88.0 [+78.5, +97.5] | +17.6 [−5.9, +41.1] | 5/5 |
| BACK, per attempt | 32.0% | 45.3% | 52.6% | +7.3 [−28.7, +43.3] | +20.6 [−19.1, +60.3] | 2/5 |
| Dynamic goals, per attempt | 74.6% | 29.4% | 84.3% | +54.9 [+36.5, +73.2] | +9.7 [−2.0, +21.5] | 5/5 |
| STATIC goals, per attempt | 88.2% | 90.6% | 91.7% | +1.1 [−7.8, +10.0] | +3.5 [−3.4, +10.4] | 4/5 |

Per seed, all six tasks (his / ours B1 / B2): 7: 19.0 / 0.0 / 34.0; 107: 19.3 / 0.3 / 31.7; 207: 17.7 / 0.0 / 42.3; 307: 7.3 / 1.0 / 51.0; 407: 15.7 / 0.0 / 24.7. B1's models score as they did on B1's own test range (his 15.8% here against 16.5%, ours 0.3% against 0.6%).

**Bar: met on both questions.**
- **Order (B2 − B1 `ours`):** the whole interval is above 0, so success first fixes the collapse.
- **Whole recipe (B2 − `his`):** the lower bound (+3.6) is above −5, so our recipe (our reward plus success-first order) is adopted as Track B's reward. It is in fact ahead of his on every seed.

**What happened.**
- **B2 tries every task; his waits.** B2's episodes end in a timeout 10.7% of the time against 54.4% for his. It completes more tasks (3.8 against 2.9 per episode) and crashes more (52.6% against 29.8%).
  - Per attempt, B2's crash rate is close to his on every task except BACK: FRONT 6% against 4%, LEFT 13 / 11, RIGHT 9 / 9, PASS left 8 / 3, PASS right 4 / 8, STATIC 8 / 8, **BACK 41 / 13**.
  - The extra crashes come mostly from attempting more tasks per episode and from BACK.
- **BACK is the bottleneck for every arm, in two different ways.**
  - BACK as an episode's first task succeeds 100% for B2 and his: every episode starts with ego 35 m behind its car. After another task ego is usually beside or ahead of the car, and has to drop back (slow below the car's speed, let it pass, then move in behind).
  - **His reward never learned to drop back.** After any dynamic task its BACK success is 0% on all 5 seeds. It mostly times out (62–100% after FRONT, LEFT and both PASS tasks); after RIGHT it crashes. Its monitoring BACK score peaked at 1–1.5M steps (42–82%) and decayed to about 20% by 4M on every seed.
  - **B2 learned it on 2 of 5 seeds.** Seeds 207 and 307 drop back every time (100% after every task but RIGHT). Seeds 7, 107 and 407 never did: 0% after FRONT, LEFT, RIGHT and both PASS tasks, crashing 66–100% of those attempts.
  - BACK ends 22.5% of all B2 episodes. Seed 307 learned to drop back in round 1, seed 207 late in round 2 (monitoring BACK 52% → 82% at 3.3–3.5M). The other three stayed flat at 17–25% from 1.3M to 4M, through all of round 2.
  - This is the reach study's open failure again: its adopted recipe "could not drop back to a slot behind" the same car (Step 9), and rammed cars at full speed rather than brake (8g).
- **BACK straight after RIGHT, on the same car, crashes in every arm and every seed, and it is the policy's doing.**
  - B2: 83 of 83 such attempts, his 47 of 58, B1 `ours` 10 of 17, about 0.5 s after the switch (medians 0.3–0.6 s; at most 1.9 s). It ends 5.5% of B2's episodes.
  - At the switch ego is beside the car in the right lane (−1 to +5 m from it, at its speed).
  - Replaying test episodes to the switch ([`checks/right_back_replay.py`](checks/right_back_replay.py); 6 episodes each of B2 seeds 7, 207 and 307) shows the cause. The policy steers left into the car at once, or within 1 s. Braking (SLOWER) or holding course (IDLE) instead avoids the crash in every case.
  - So it is the drop-back skill failing at its first step: move in behind the car only after falling back. Even seeds 207 and 307, which drop back after LEFT every time, do not do it after RIGHT. His policy mostly brakes here and then times out.
  - *Corrected 2026-12-05:* the first version of this note called it a task-sequence problem for Track A. The replay showed otherwise.
- **FRONT give-up did not happen.** FRONT is B2's best dynamic task (92%). Seed 407 timed out in 30% of its test episodes: 41 of its 89 timeouts are BACK after LEFT or PASS left, and 24 are FRONT after STATIC or PASS left. The next highest is seed 307 at 18%.
- **Update sizes:** mean `train/approx_kl` per update was 2.6–3.3e-4 in round 1 and 2.3–2.9e-4 in round 2, against 3.4–3.8e-5 for his, as in B1.

**Predictions:**
1. **Right.** Round 1 did not collapse: 0–3% training timeouts and 63–84% crashes at 2M.
2. **Partly right.** Round 2 lowered crashes on every seed within 500k steps, but by only 1–15 points. The FRONT give-up did not appear; a smaller give-up on BACK did, on seed 407.
3. **First half right, second half wrong.** B2 beat B1 `ours` (whole interval above 0). It did not stay below his at 5–15%: it reached 36.7% and beat his. FRONT was its best dynamic task, not its weakest; BACK was the weakest.
4. **Briefly right.** Round 1 still timed out in 16–53% of its training episodes at 1M, and in 0–3% by 2M.

**What this does and does not show.**
- It shows that, on Marcos's scenario and from scratch, our three-term reward with success-first order learns more than his eight-term reward in the same 4M steps. The two rounds together use the same budget as his single round.
- It does not show which part of his reward holds his runs back. For example, his shaping might pull them toward waiting, or the reward scale might throttle updates. B2 changed the whole recipe at once by design.
- It does not settle safety. Its crash rate is higher, so for a driving policy the next step has to lower crashes without bringing back the waiting.

**Proposed next (B3, one IV, not run; it needs the user's approval).** Practice starts in round 1.
- **The change:** round 1 starts some episodes with ego placed ahead of, beside or behind the first task's car, near at first. B2 starts every episode the natural way, with ego behind its car.
- **Everything else as B2:** success-only round 1, round 2 `c1w0t4` with natural starts, 2M + 2M steps, the same 5 seeds. The test is on a new fresh range, with B2's models retested on it.
- **Why this:**
  - B2's remaining failure is a skill that 3 of 5 seeds never found in 4M steps: dropping back behind a car. A policy that never succeeds at it gets no success signal from it, so more of the same training does not help. Those three seeds stayed flat through all of round 2.
  - In the reach study the same kind of skill (passing) was learned only from practice starts near success (P4), under success-only reward first. The adopted recipe (O) kept that practice round.
  - The start rule says nothing about which task is active. It means each subgoal is practised from wherever a previous subgoal could have left the car, which is what a DFA chain needs.
- **Not chosen:**
  - A longer round 2: the three stuck seeds were flat for 2.7M steps.
  - Weighting the task draw toward failing tasks: it gives more of the same attempts with 0% success.
  - BACK-specific shaping: it is task-specific, and his shaped reward never learned to drop back either.
  - A larger entropy bonus: it is already 0.01.
- **Needs:** a start-placement option in Marcos's environment (default unchanged), designed and tested before any run.

## B3: practice starts in round 1

**Why.** B2's main remaining failure is not dropping back behind a car. In every task episode starts with ego 35 m behind its car at 20 m/s, so a slot is never behind ego at the start of an episode. A policy meets a slot it must fall back to only after finishing an earlier task.
- Seeds 7, 107 and 407 never learned to drop back in 4M steps: 0% BACK success after FRONT, LEFT, RIGHT and both PASS tasks. Their monitoring BACK score was flat at 17–25% from 1.3M steps to the end.
- With no success on those starts, PPO has nothing to reinforce there, and the crash cost in round 2 did not change it.
- In the reach study, passing was learned in the same situation only once practice started next to success (P4, under the success-only reward), and the adopted recipe kept that round.
- The user approved the design on 2026-12-05 ("Yes, design B3"). Launching it is a separate go-ahead.

**The practice-start rule.** At reset, with probability 0.5, ego is moved next to its car before the first task is drawn:
- **Where:** a uniform offset from −40 to +40 m along the road from the car, in a uniform lane (any of the 3). It is never within 10 m of the car in the car's lane.
- **Speed:** the car's own speed, like the state a finished slot task leaves.
- Everything else stays as drawn: traffic, the car's speed and lane, the task sequence and static waypoints. The rule uses its own random generator, so those match the natural episode of the same seed (tested). A static first task is placed 60–90 m ahead of ego's new position, so it stays reachable.
- **Why this rule:**
  - It does not look at the task, so it carries over to any task set or DFA unchanged. It practises each subgoal from wherever a previous subgoal could have left the car.
  - Offsets form a continuum from easy (just behind a slot) to hard (well ahead of it), which is what a skill learned from near success needs.
  - Measured on 4,000 practice starts, ego begins ahead of its first task's slot (so it must drop back) in 28% of them: BACK 56%, LEFT 44%, RIGHT 46%, FRONT 20%, both PASS tasks 21–22%, STATIC 0%. In natural starts this never happens.
- **Why these numbers:**
  - ±40 m covers every slot's position (FRONT +20 m, BACK −15 m, LEFT and RIGHT 0 m, PASS +20 m) with margin.
  - 0.5 keeps half of round 1 on natural starts, the reach study's mixed starts.
  - 10 m in the car's lane leaves 5 m between bumpers.
  - None of these was tuned; they are fixed before the run.

**Design.**

| | |
|---|---|
| IV | Round 1's start states: B2 starts every episode naturally; B3 starts half of round 1's episodes with the practice rule. |
| Control | B2 (`trackb_b2_r1_seed{N}` for round 1, `trackb_b2_r2_seed{N}` for round 2), same seeds |
| Round 1 | `trackb_b3_r1_seed{N}`: success only, from scratch, 2M steps, learning rate 3e-5 → 2e-5, task file [`configs/mixed_tasks_practice.json`](configs/mixed_tasks_practice.json) (Marcos's `mixed_tasks.json` plus `practice_starts`) |
| Round 2 | `trackb_b3_r2_seed{N}`: `c1w0t4` from round 1's final model, 2M steps, 2e-5 → 1e-5, natural starts (`task_wrapper/mixed_tasks.json`), exactly as B2's round 2 |
| Monitoring and tests | Natural starts only: `evaluate()` removes `practice_starts` from a copy of the configuration (tested) |
| Seeds | 7, 107, 207, 307, 407 |
| Primary measure | All-six success on 300 fresh test episodes, seeds **42,000–42,299**, final checkpoint, deterministic. B3's 5 final models, B2's 5 and B1 `his`'s 5 are all tested on them. |
| Mechanism measure | Per seed, BACK success after a FRONT, LEFT, RIGHT or PASS task ("drop-back"); B2 on 41,000+: 2 of 5 seeds at or above 50% |
| Secondary measures | Collision and timeout rates, per-task success, BACK after RIGHT, round-1 training episodes split by start type (new `practice_start` column), learning curves |

**Code change** (defaults unchanged; Marcos's 50 `task_wrapper` tests and Track B's 20 pass):
- `task_wrapper/task_distribution.py`: an optional `practice_starts` block in the task file is validated (exactly probability, offset_range, min_same_lane_gap and speed `match_car`) and applied at reset, before the first draw. `info["practice_start"]` records the placement. Without the block nothing runs; with probability 0 episodes are identical to natural ones (tested).
- `task_wrapper/evaluate.py`: drops `practice_starts`, so monitoring and tests always start naturally.
- `task_wrapper/train.py`: when a run has practice starts, `training_episodes.csv` gets a `practice_start` column. Other runs' logs are unchanged.
- `track_b/stages.py` and `run_arms.py`: a round can name its own task file (`rounds.r1.task_distribution`).
- Smoke runs (2,000 and 1,000 steps, deleted afterwards): round 1 recorded the block in `run.json` and logged 7 of 18 episodes as practice starts. Every monitoring episode started 35 m behind the car. Round 2 had no block and the usual columns.

**Predictions** (written before any B3 run):
1. **Drop-back is learned on at least 4 of 5 seeds:** BACK success after FRONT, LEFT, RIGHT or PASS tasks at or above 50% (B2: 2 of 5). BACK right after RIGHT is above 0% on at least 3 seeds (B2: 0% on every seed).
2. **B3 beats B2 on all six,** at about 45–55% against B2's level, with fewer crashes (about −10 points). BACK crashes ended 22.5% of B2's test episodes.
3. **Round 1's natural-start monitoring starts slower than B2's,** because only half of its episodes start naturally, and catches up to within a few points by 2M.
4. **Risk:** with less practice of the natural approach (35 m behind at 20 m/s), FRONT and other first tasks could lose a few points.
5. **Risk:** if dropping back needs more than reachable starts (for example many seconds of braking before any success), seeds may still not find it. Prediction 1 would then fail while the start rule worked as designed.

**Bar.**
- **Adopt practice starts** into Track B's recipe if the 95% interval of B3 − B2 on all six has its lower bound above 0. It adds a moving part to training, so it has to show a clear gain.
- **If all six does not clear the bar but drop-back is learned on more seeds** (prediction 1 holds), the rule did its job and something else limits all six; the next change is chosen from what fails.
- **If neither moves,** drop-back needs more than start states; the next candidates are a longer practice round or a braking-specific diagnosis.
- Collisions are reported alongside. A gain in all six that comes with more crashes is flagged, not adopted silently.

**No early stop.** Fixed at 4M steps (2M + 2M), as B2.

**Cost.** As B2: about 1.1 h for both rounds (5 runs at a time), plus about 10 min to test 15 models.

**Training check at 1M (23:22, round 1, before any test).** All 5 runs at about 1,000 steps/s, no errors. Monitoring (100 deterministic natural-start episodes on 10,000–10,099, curves only), mean of 5 seeds, *tasks completed / all six / collision / timeout / BACK success*:

| Run | 0.5M | 1M |
|---|---|---|
| B3 round 1 | 0.96 / 0% / 36% / 63% / 18% | 2.68 / 12% / 73% / 15% / 22% |
| B2 round 1 | 0.53 / 0% / 17% / 78% / 5% | 1.25 / 2% / 36% / 54% / 28% |

- B3 is ahead early, the opposite of prediction 3 (it said B3 would start slower). All five seeds complete 1.9–3.0 tasks against B2's 0.5–1.9.
- Natural and practice training episodes score alike (all six 14–19% against 12–16% at 1M), so the practice half is not starving the natural approach.
- BACK in monitoring is not yet ahead (22% against 28%), but it is even across seeds (19–27%) where B2's is spread (0–65%). This is a curve, not the test; prediction 1 is judged on the test set.
- Round 1 has no crash cost, so its high crash rate is expected (B2 round 1 ended at 45–79%).

**Round switch (23:42).** Round 1 finished on all 5 seeds (23:04–23:40, exit code 0). Each round-2 run loaded its seed's round-1 model (`run.json` `initialization`), has no `practice_starts` block and no `practice_start` column. Round 1's last monitoring point (2M), same format:

| Run | Seed 7 | 107 | 207 | 307 | 407 | Mean |
|---|---|---|---|---|---|---|
| B3 round 1 | 4.11 / 49% / 40% / 11% / 82% | 3.05 / 18% / 82% / 0% / 24% | 4.66 / 58% / 41% / 1% / 88% | 4.53 / 50% / 46% / 4% / 85% | 3.44 / 28% / 72% / 0% / 20% | 3.96 / 41% / 56% / 3% / 60% |
| B2 round 1 | 3.17 / 22% / 78% / 0% / 17% | 3.33 / 24% / 76% / 0% / 24% | 2.44 / 10% / 75% / 15% / 30% | 3.64 / 30% / 45% / 25% / 81% | 3.21 / 21% / 79% / 0% / 19% | 3.16 / 21% / 71% / 8% / 34% |

- BACK in monitoring is at 82–88% on three seeds (7, 207, 307) against one in B2 (307). Seeds 107 and 407 are still at 20–24%, as in B2.
- Training episodes from practice starts and natural starts still score alike (all six 15–35% against 16–42%).

**Training finished (written 00:20, before the final test).** All 10 runs finished with exit code 0. Round 1 ran 23:04–23:41 and round 2 23:40–00:17, about 1,000 steps/s per run. Monitoring cells read *tasks completed / all six / collision / timeout / BACK success*; the 2M and 4M points are each round's final monitoring.

| Run | Seed | 1M | 2M (round switch) | 3M | 4M |
|---|---:|---|---|---|---|
| B3, monitoring | 7 | 2.89/15%/77%/8%/19% | 4.11/49%/40%/11%/82% | 3.15/28%/30%/42%/84% | 4.47/56%/36%/8%/86% |
| B3, monitoring | 107 | 3.00/15%/81%/4%/27% | 3.05/18%/82%/0%/24% | 4.48/51%/49%/0%/89% | 4.52/59%/39%/2%/86% |
| B3, monitoring | 207 | 2.88/13%/79%/8%/19% | 4.66/58%/41%/1%/88% | 4.50/54%/35%/11%/89% | 4.71/62%/36%/2%/89% |
| B3, monitoring | 307 | 2.74/11%/77%/12%/22% | 4.53/50%/46%/4%/85% | 3.19/30%/42%/28%/88% | 4.47/53%/46%/1%/90% |
| B3, monitoring | 407 | 1.91/4%/53%/43%/23% | 3.44/28%/72%/0%/20% | 4.21/50%/36%/14%/87% | 4.55/58%/34%/8%/89% |
| B3, monitoring, mean | | 2.68/12%/73%/15%/22% | 3.96/41%/56%/3%/60% | 3.91/43%/38%/19%/87% | 4.54/58%/38%/4%/88% |
| B2, monitoring, mean | | 1.25/2%/36%/54%/28% | 3.16/21%/71%/8%/34% | 3.45/27%/62%/11%/35% | 3.75/34%/54%/12%/46% |

- Seeds 107 and 407, still at 20–24% BACK when round 1 ended, reached 86–89% in round 2. Every B3 seed ends at 86–90% BACK in monitoring, against 2 of 5 B2 seeds.
- Round 2's last 100k training steps (stochastic): all six 45–58% and collision 41–53% per seed (B2: 29–55% and 44–71%).
- Monitoring is 100 episodes on the curve seeds; the verdict comes from the test on 42,000–42,299.

**Results (2026-12-06, 00:40).** Every final model was tested once on 300 deterministic episodes, seeds 42,000–42,299: B3's 5, B2's 5 and B1 `his`'s 5.
- Full tables: [`results/b3/comparison.md`](results/b3/comparison.md).
- Curves: [`results/b3/learning_curves.png`](results/b3/learning_curves.png).
- Per task and by the task before BACK: [`results/b3/task_outcomes.json`](results/b3/task_outcomes.json).
- Hand-overs from beside the car: [`results/b3/handover.json`](results/b3/handover.json), [`handover_placed.out`](results/b3/handover_placed.out) and [`handover_feasible.out`](results/b3/handover_feasible.out), from [`checks/handover.py`](checks/handover.py).

| Measure | his (B1) | B2 | **B3** | B3 − B2 | B3 − his | B3 ahead of B2 |
|---|---:|---:|---:|---|---|---:|
| **All six tasks completed** | 18.4% | 40.1% | **60.0%** | **+19.9 [+4.6, +35.2], p 0.023** | +41.6 [+37.3, +45.9], p < 0.001 | 4/5 |
| Tasks completed per episode | 3.0 | 3.9 | 4.7 | +0.72 [+0.27, +1.17] | +1.67 [+1.19, +2.15] | 5/5 |
| Collision | 27.9% | 51.2% | 35.3% | −15.9 [−39.8, +7.9], p 0.14 | +7.3 [−3.2, +17.9] | fewer on 4/5 |
| Timeout | 53.7% | 8.7% | 4.7% | −3.9 [−15.5, +7.7] | −48.9 [−61.2, −36.7] | |
| FRONT, per attempt | 73.9% | 92.9% | 94.8% | +1.9 [−3.6, +7.4] | +20.9 [−2.6, +44.5] | 3/5 |
| BACK, per attempt | 36.7% | 54.9% | 89.5% | +34.6 [−4.0, +73.3] | +52.8 [+48.2, +57.4] | 5/5 |
| LEFT / RIGHT, per attempt | 89.3 / 72.3% | 87.4 / 89.1% | 90.7 / 88.1% | +3.2 / −1.0 | +1.4 / +15.8 | |
| PASS left / right, per attempt | 92.9 / 90.5% | 91.8 / 96.0% | 92.2 / 95.1% | +0.4 / −0.9 | −0.7 / +4.6 | |
| Dynamic goals, per attempt | 75.9% | 85.3% | 91.8% | +6.5 [+1.6, +11.4] | +15.9 [+9.8, +22.0] | 5/5 |
| STATIC goals, per attempt | 86.9% | 91.8% | 93.1% | +1.3 [−1.5, +4.2] | +6.3 [−2.5, +15.0] | 3/5 |

Per seed, all six tasks (his / B2 / B3): 7: 23.3 / 36.0 / 64.0; 107: 23.0 / 33.0 / 61.3; 207: 17.0 / 43.7 / 63.7; 307: 11.3 / 56.0 / 54.7; 407: 17.3 / 32.0 / 56.3. B2 and his score close to their B2-test values (40.1% against 36.7%, 18.4% against 15.8%).

**Bar: met.** The lower bound of B3 − B2 on all six is +4.6, above 0. **Practice starts in round 1 are adopted into Track B's recipe**, and B3 is the new reference. Crashes fell on 4 of 5 seeds (−15.9 points), but that interval includes 0, so no safety gain is claimed.

**What happened.**
- **Practice starts taught dropping back, the skill they were aimed at.**
  - BACK after FRONT or either PASS task is 100% on all 5 B3 seeds. In B2 it was 100% on seeds 207 and 307 and 0% on the other three.
  - BACK per attempt rose from 54.9% to 89.5%. BACK crashes now end 7.0% of episodes, against 24.3% in B2.
  - The other tasks moved by 3 points or less per attempt, so the gain is BACK. Seed 307, which B2 had already taught to drop back, is level (−1.3).
- **Round 1 learned faster, not slower.** At 1M steps B3 completed 2.68 tasks per monitoring episode against B2's 1.25. Training episodes from practice and natural starts scored alike throughout, so the practice half did not starve the natural approach.
- **The largest remaining failure is the hand-over from beside the car.** When LEFT or RIGHT finishes, ego is beside its car at the car's speed (−0.3 to +4.9 m along the road). If the next target lies across the car's lane, the policy steers toward it at once and hits the car. Crashes within 1 s of a task switch are 23.9% of B3's test episodes, out of 35.3% in all; 19.5 points come right after LEFT or RIGHT. It has two parts.
  - **BACK after a side task works from one side only.** Seeds 7 and 107 succeed after RIGHT (19/19) and fail after LEFT (0/20); seeds 207, 307 and 407 the reverse (15–17 of 15–17 against 0 of 19–20).
    - On the failing side the first action is a lane change toward the car's lane, and the crash follows in 0.3–0.5 s. On the working side the policy brakes for about 1.7 s, then moves over.
    - Placed beside its car by the practice rule, with BACK as the first task, each model splits the same way: 10/10 on its working side, 1–3/10 on the other. So the side, not having just finished a task, decides it.
    - No monitoring point of any B2 or B3 run had a single BACK success after both LEFT and RIGHT. Once a side is learned, the other stays at 0% for the rest of training.
  - **Crossing to the other side of the car (LEFT → RIGHT or RIGHT → LEFT) failed on all 433 attempts in this test, in every arm.** That is B3 168, B2 144 and his 121, every one a crash (median 0.3 s, at most 0.9 s). It ends 11.2% of B3's episodes.
    - It is possible. From each of the first 12 such switches of B3 seed 7, a scripted driver completed the task in 9–10 of 10 plans: gain or lose 6–15 m on the car first, then change two lanes and match the slot. It took 11–19 s (crude speed control), inside the 20 s limit.
    - So, like BACK after RIGHT in B2, it is a policy failure, not a sampling one; nothing goes to Track A.
- **Other crash sources are small and spread:** STATIC 7.3% of episodes (mostly after BACK or another STATIC), FRONT 3.6% (mostly after BACK) and PASS left 2.9%.
- **Update sizes:** mean `train/approx_kl` per update was 2.7–3.3e-4 in round 1 and 2.4–2.8e-4 in round 2, as in B2.

**Predictions:**
1. **Main part right, sub-part wrong.** BACK after FRONT, LEFT, RIGHT or PASS is 79–80% on all 5 seeds (bar: at least 50% on 4 of 5; B2: 2 of 5). BACK right after RIGHT is above 0% on 2 seeds (7, 107), not 3: the failure became one-sided per seed rather than disappearing.
2. **Direction right, size larger.** All six is 60.0% (predicted 45–55%) against B2's 40.1%. Crashes are −15.9 points (predicted about −10), but with an interval that includes 0.
3. **Wrong.** Round 1 started faster than B2, not slower.
4. **Did not happen.** FRONT is +1.9 points, not lower.
5. **Not triggered** for BACK after FRONT and PASS tasks. It describes the hand-overs from beside the car: practice starts covered those positions, but the policies learned them on one side at most.

**What this does and does not show.**
- It shows that half of round 1 on practice starts raises all six by about 20 points over B2 at the same cost (4M steps), mostly by teaching every seed to drop back.
- It does not show that 0.5 and ±40 m are good values; they were fixed beforehand and not tuned.
- It does not show a safety gain: crashes fell on 4 of 5 seeds, but not significantly, and 35% of B3's test episodes still end in a crash.
- Practice starts as designed do not teach hand-overs from beside the car. Every policy we have trained, Marcos's included, turns into the car there.

**Demo videos (2026-12-07).** [`results/b3/demos/`](results/b3/demos/README.md), made by `track_b/demo.py` (read-only; nothing trained, no new test seeds). Three replays of B3's test episodes by the training-seed-7 models, picked by fixed rules from the test records, each checked against its record:
1. B3's first all-six success with a PASS and BACK right after FRONT or a PASS (seed 42,008).
2. B3's first episode ending in a LEFT↔RIGHT crossing crash (seed 42,002).
3. Marcos's reward (B1 `his`, same training) on episode 1: it finishes FRONT, then stays a lane over from the BACK box until the task times out.

**Proposed next (B4, one IV, not designed; it needs the user's approval).** Practice starts where a task ends.
- **The change:** B3's practice placement is uniform, −40 to +40 m from the car in any lane. B4 would place ego where a randomly drawn dynamic task ends (FRONT, BACK, LEFT, RIGHT or either PASS), with some jitter, at the car's speed. The episode's own tasks are then drawn as usual.
- **Everything else as B3:** practice in half of round 1, success-only round 1, round 2 `c1w0t4` with natural starts, 2M + 2M steps, the same 5 seeds. The test is on a new fresh range, with B3's models retested on it.
- **Why this:**
  - Hand-overs from beside the car end about 19.5% of B3's episodes and are its largest failure.
  - B3's rule puts ego beside its car (adjacent lane, within 5 m) in about 8% of practice starts. A task-end rule would do so in about a third, roughly 4 times as many hand-over practice starts with BACK or the other side next.
  - B3 shows the policy can learn to brake first from beside its car (each seed did, on one side) at B3's density.
  - The rule still ignores the active task. For a DFA it means practising each subgoal from where another subgoal is satisfied, which is exactly where the automaton switches.
- **Not chosen:**
  - **Left–right mirroring:** it would fix only BACK after the unlearned side, not crossing (0% both ways), and it builds in road symmetry.
  - **An action shield against lane changes into an occupied lane:** it would likely cut these crashes, but it changes the agent, a bigger decision for the shared baseline. Kept for later.
  - **Longer training:** no run gained its second side in more than 2.5M further steps.
- **Expected (rough, to be fixed in the design):**
  - BACK after both side tasks on at least 3 seeds.
  - Crossing above 0% on at least 3 seeds. This is less certain, because crossing needs a longer plan.
  - All six about +5 to +15 points over B3.
- **Cost:** about 1.2 h, as B3, plus a small placement option in `task_distribution.py` (defaults unchanged), designed and tested before any run.


## B4: practice starts where a task ends

**Why.** B3's largest remaining failure is the hand-over from beside the car. When LEFT or RIGHT finishes and the next target is across the car's lane, or behind it, the policy steers into the car.
- Every episode starts with ego 35.0 m behind its car (300 of 300 test episodes; `lead_vehicle_gap` in `baseline_dynamic_waypoint/config.py`). The car is always in the centre lane. A state beside the car is reached only by finishing LEFT or RIGHT first, so it is rare early in training and depends on the policy's own success.
- Per transition on B3's test (42,000–42,299, 5 seeds pooled): from the natural start, every task succeeds 95–100%. LEFT→RIGHT and RIGHT→LEFT succeed 0% (168 attempts, all crashes); BACK after LEFT 54.5% and after RIGHT 39.2%, one side per seed.
- Marcos's latest model has the same failure on its own test (30,000–30,299): 0 of 41 crossings, all crashes, ending 13.7% of its episodes. So it is not specific to our reward or training.
- B3's uniform rule puts ego beside the car (next lane, within 5 m) in 9.6% of practice starts (measured on 2,000). The scripted driver completes the crossing from all 12 such states tried, so it is learnable but under-practised.
- A teammate (Narelle) raised the same point independently on 2026-12-07: a fixed start teaches only transitions out of "behind the car".
- The user approved B4 on 2026-12-07 ("yes", to "Should I design and run B4?").

**The task-end rule.** At reset, with probability 0.5 (as B3), ego is placed where a randomly drawn dynamic task would leave it, before the first task is drawn:
- **Which end:** FRONT, BACK, LEFT, RIGHT, PASS LEFT or PASS RIGHT, uniform (the six dynamic tasks, as drawn). STATIC is left out: it ends at a point, not at a pose relative to the car.
- **Where** (`task_end_pose` in `task_distribution.py`, the same poses as `task_wrapper/check_task_reachability.py`): FRONT 20 m ahead and BACK 15 m behind in the car's lane; LEFT and RIGHT level with the car one lane over; a PASS 20 m ahead in its passing lane (the middle of its 15–25 m success band). Then a uniform jitter of up to ±5 m along the road (the goal radius), at the lane centre.
- **Speed:** the car's own speed, as in B3.
- Everything else as B3: same generator, so the same episodes become practice starts as in B3 (tested), and traffic, the car and the task draws are unchanged.
- **Effect:** ego starts beside the car in 33.3% of practice starts, against 9.6% for B3's rule (2,000 starts each): about 3.5 times the hand-over practice. Each of the six ends is drawn about 1/6 of the time.
- **Why this rule for the DFA goal:** it practises each subgoal from where another subgoal was satisfied, which is exactly where an automaton switches tasks. It still ignores the active task.
- The values (0.5, ±5 m, uniform over six ends) are fixed before the run and not tuned.

**Design.**

| | |
|---|---|
| IV | Where round 1's practice starts are placed: B3 uniform (−40..+40 m, any lane), B4 at a task's end pose (±5 m). |
| Control | B3 (`trackb_b3_r1_seed{N}` for round 1, `trackb_b3_r2_seed{N}` for round 2), same seeds |
| Round 1 | `trackb_b4_r1_seed{N}`: success only, from scratch, 2M steps, learning rate 3e-5 → 2e-5, task file [`configs/mixed_tasks_task_end.json`](configs/mixed_tasks_task_end.json) (B3's task file with only `practice_starts` changed) |
| Round 2 | `trackb_b4_r2_seed{N}`: `c1w0t4` from round 1's final model, 2M steps, 2e-5 → 1e-5, natural starts, exactly as B3's round 2 |
| Monitoring and tests | Natural starts only, as in B3 |
| Seeds | 7, 107, 207, 307, 407 |
| Primary measure | All-six success on 300 fresh test episodes, seeds **43,000–43,299**, final checkpoint, deterministic. B4's 5 final models, B3's 5 and B1 `his`'s 5 are all tested on them. |
| Mechanism measures | Per seed, from the test's task attempts ([`checks/transitions.py`](checks/transitions.py)): crossing success (LEFT→RIGHT and RIGHT→LEFT), and BACK success after LEFT and after RIGHT |
| Secondary measures | Collision and timeout rates, per-task success, the full transition table, drop-back after FRONT and PASS, STATIC→BACK, round-1 training episodes split by start type, learning curves |

**Code change** (defaults unchanged; Marcos's 50 `task_wrapper` tests and Track B's 27 pass):
- `task_wrapper/task_distribution.py`: `practice_starts` may now carry `placement: task_end` with `jitter` (0–5 m) instead of B3's `offset_range` and `min_same_lane_gap`. B3's block is validated and placed exactly as before (same random draws). `info["practice_start"]` also records `task_end`.
- `track_b/stages.py`: stage `b4`. Its commands differ from B3's only in the run names, the task file, the iv fields and the control run (tested).
- `track_b/checks/transitions.py`: success, crash and attempts per (previous task → next task), per seed and pooled, from saved test records. Read-only.
- Smoke run (2,000 steps, deleted afterwards): `run.json` recorded the block; 12 of 30 training episodes were practice starts; every monitoring episode started 35 m behind the car.

**Predictions** (written before any B4 run):
1. **Crossing is learned on at least 3 of 5 seeds:** LEFT→RIGHT or RIGHT→LEFT success above 0% (B3: 0% on every seed). This is the least certain: a crossing needs gaining or losing 6–15 m on the car before two lane changes.
2. **BACK from both sides:** BACK after LEFT and after RIGHT both at or above 50% on at least 3 seeds (B3: one side per seed).
3. **All six:** B4 beats B3 by about +5 to +15 points, with fewer crashes (hand-overs ended about 19.5% of B3's test episodes).
4. **Risk:** B4 drops B3's spread placements (far ahead, far behind, other lanes). Drop-back after FRONT and PASS should hold (those ends are practised), but STATIC→BACK (B3 97%) could fall, since STATIC ends far from the car.
5. Round 1's natural-start monitoring looks like B3's.

**Bar.**
- **Adopt the task-end placement in place of B3's uniform one** if the 95% interval of B4 − B3 on all six has its lower bound above −5 points *and* prediction 1 or 2 holds. The rule is a swap of equal complexity, not an added part, and it matches how a DFA hands over tasks, so no loss on all six plus a learned hand-over is enough.
- **If all six is clearly worse** (the whole interval below 0): B3's spread of starts mattered; keep B3, and the next candidate is a mix of both placements.
- **If neither mechanism moves:** start states alone do not teach the hand-over; the next step is a diagnosis of why the policy turns into the car (candidates: a longer practice round, or an action shield, which changes the agent and is a bigger decision).
- Collisions are reported alongside; a gain with more crashes is flagged.

**No early stop.** Fixed at 4M steps (2M + 2M), as B3.

**Cost.** As B3: about 1.2 h for both rounds (5 runs at a time), plus about 10 min to test 15 models.

**Added after launch, before any B4 result (2026-12-07): how much transition practice training already gives.**
Read-only, at the user's request ([`checks/practice_share.py`](checks/practice_share.py);
[`results/practice_share.md`](results/practice_share.md)). B4's predictions and bar above are unchanged.
- **Transitions are practised, once tasks get finished.** Once a policy finishes tasks (after about 1.5M steps from scratch),
  70–80% of training task attempts start where the task before them ended (B3 round 2: 79%; Marcos's TW3: 80%). The fixed start dominates only early:
  about 80% of attempts in the first 500k steps. So "a fixed start teaches only transitions out of behind the car"
  holds for each episode's first task and for early training, not for training as a whole.
- **But the practice is gated and uneven.** A task's end is practised from only after that task succeeds, and each
  ordered pair of tasks is about 1.8% of later attempts; a crossing is 3.6%. Estimated crossings per run: about 900 in
  B3's round 1 and 1,400 in round 2, against 26,000–39,000 later attempts.
- **Crossings are learned briefly, then lost** (monitoring checkpoints, natural starts, 5 seeds pooled). B3 round 1:
  1 of 4 at 0.25M and 3 of 12 at 0.76M, then 0 of 43–58 from 1M on. B1 `his`: up to 5 of 28 at 2.27M, then 0 of 44
  at 3.78M. B2 round 1: 4 of 39 at 1.51M. So the policy itself has crossed within the 20 s task limit.
- **What is at stake** (exact, over all task lists): 15.4% of six-task lists hold a crossing, 17.0% hold BACK right
  after LEFT or RIGHT, and 29.5% one or the other. While crossings always fail, all six cannot pass 84.6%.
- **What it means for reading B4** (estimates). B4's practice starts give about 100 crossing attempts per seed in
  round 1's first 500k steps, against about 30 from B3's rule and about 50 from later tasks then. Over the whole run
  that is only about a tenth more crossings than B3. So B4 tests whether early practice from beside the car is
  enough. If crossings stay at 0%, the evidence points to the rare case being crowded out by the habit that pays on
  the other ~96% of later attempts (head for the goal lane at speed). A candidate then is drawing hard transitions
  more often; it would be proposed only after B4's results, as one change.
- **The reach study had the same blind spot.** Every episode started behind the target (a random car 30–120 m
  ahead, any lane) and had one goal, so training never included a switch, and its single-goal test matched that.
  Its chained-goal evaluation ([`chains/summary.md`](../baseline_dynamic_reach/results/chains/summary.md)) found
  the same failure: with the same car, LEFT→RIGHT reached 0 of 122 and RIGHT→LEFT 0 of 133, all crashes.

### B4 results

**Training (2026-12-07).** All 10 runs finished with exit code 0. Round 1 ran 15:40–16:11 and round 2 16:10–16:44.
Final tests ran once, at 16:45, on **43,000–43,299** (now spent): B4's 5 final models, B3's 5 and B1 `his`'s 5.
Table: [`results/b4/comparison.md`](results/b4/comparison.md); curves:
[`results/b4/learning_curves.png`](results/b4/learning_curves.png); transitions:
[`results/b4/transitions.md`](results/b4/transitions.md).

| Measure (300 test episodes, 5 seeds) | B3, uniform starts | B4, task-end starts | B4 − B3 [95% interval] | B4 ahead |
|---|---:|---:|---|---:|
| All six tasks | 56.3% | 53.4% | −2.9 [−9.0, +3.2] | 2/5 |
| Episode ends in a crash | 38.3% | 41.3% | +3.1 [−5.9, +12.0] | – |
| Timeout | 5.4% | 5.3% | −0.1 [−5.2, +5.0] | – |
| Tasks completed | 4.4 | 4.3 | −0.16 [−0.36, +0.05] | 0/5 |

Against Marcos's reward (B1 `his`, 13.2% on these episodes): B4 +40.2 [+31.1, +49.3], ahead on 5 of 5.

| Hand-over (seeds pooled) | B3 | B4 | his |
|---|---|---|---|
| Crossing LEFT↔RIGHT | 0 of 261 | 0 of 249 | 0 of 193 |
| BACK after LEFT | 59% (93) | 78% (87) | 0% (80) |
| BACK after RIGHT | 38% (112) | 18% (115) | 0% (79) |
| LEFT → FRONT | 100% (86) | 79% (87) | 61% (83) |
| FRONT → BACK, PASS → BACK | 100%, 100% | 100%, 100% | 0%, 0% |
| STATIC → BACK | 96% (115) | 90% (108) | 8% (88) |

**Predictions, checked.**
1. Crossing learned on at least 3 seeds: **no.** 0% on 5 of 5 seeds.
2. BACK from both sides at 50% or more on at least 3 seeds: **no.** Every seed is still 100% on one side and 0% on
   the other (B4: 4 seeds left, 1 right; B3: 3 left, 2 right).
3. All six +5 to +15 over B3, with fewer crashes: **no.** −2.9 points, crashes +3.1 (neither significant).
4. Risk: drop-back after FRONT and PASS held (100%); STATIC→BACK fell a little (96% → 90%). Not predicted: LEFT →
   FRONT fell from 100% to 79%, all crashes.
5. Round 1 like B3's: B4's round 1 was **better and steadier** on the natural-start monitoring episodes (49.4%,
   seeds 40–56%, against 40.6%, 18–58%), but the gap closed in round 2 (57.0% against 57.6%). Monitoring is not a
   test set.

**Bar.** Adoption needed the interval's lower bound above −5 points (it is −9.0) *and* prediction 1 or 2 (neither
holds). **The task-end placement is not adopted; B3 stays Track B's recipe.** B4 is not clearly worse either (the
interval includes 0). By the rule written before the run, neither mechanism moving means the next step is a
diagnosis of why the policy turns into the car.

**Diagnosis (read-only, after the test; not a pre-registered measure).**
- **Sampled actions** ([`checks/handover.py sampled`](checks/handover.py), added after the MetaDrive team found
  LEFT↔RIGHT fails only under deterministic actions there). Each test episode is replayed to its crossing switch, then
  the task is driven once deterministically and 10 times with sampled actions. Every crossing fails both ways in all
  15 models: 0 of 7,030 sampled tries, all crashes ([`results/b4/sampled_crossings_*.json`](results/b4/)).
- **Action odds at the switch** (B4 seed 7, B3 seed 207, 6 switches each): changing lane toward the target 64–90%,
  braking 5–27%. A crossing needs several seconds of braking (or speeding up) before any lane change, so sampling
  practically never finds it.
- **Practice** ([`results/practice_share.md`](results/practice_share.md)): crossings are about 3.6% of later task
  attempts in training; B4's starts added only about a tenth. Early in round 1 some crossings succeeded on monitoring
  (B3: 3 of 12 at 0.76M; B4: 3 of 18 at 0.76M and 1 of 50 at 1.01M), then none after that.
- So the policy has one habit for "the target is one lane over" (change lanes now) that pays on almost every other
  attempt, and the few crossing attempts never turn it around.

**Proposed next (B5, needs approval): practise the failing hand-overs.** One change against B4: the first task of a
practice episode that starts at a LEFT or RIGHT end is the far side or BACK (half each) instead of a uniform draw;
practice episodes at the other ends, and everything else, stay as B4. This raises crossing practice in round 1 from
about 2% to about 8% of episodes. It follows the user's preference for guidance through training, and the MetaDrive
team's insight ("break failures down by case, then train more on the failing case": 65 → 94 of 99 there). Not
designed or run until approved.

## Decision log

| Date | Decision | Why |
|---|---|---|
| 2026-12-04 | Track B's first comparison is a reward comparison on the shared baseline. | The reward checks (4.1–4.3) found throttling and heavy shaping. |
| 2026-12-05 | Test our whole reward function against Marcos's as one IV, not rescale-then-edit. | The user's instruction: "directly test our reward function on Marcos's setting and scenario". |
| 2026-12-05 | From scratch, 4M steps, Marcos's scratch PPO settings, mixed 20/80 scenario. | It tests the reward itself and matches his only from-scratch setting; decision 2.1 fixes the task mix. |
| 2026-12-05 | The route-violation penalty follows the reward: `reward_weights.route_violation` (default 50, `ours` 1). | It was hard-coded at 50 in `sampling_configuration()`; −50 against a +1 goal would make PASS far riskier than any crash. |
| 2026-12-05 | The timeout bug (4.2) stays unchanged in both arms. | It is not part of either reward function; it goes in a separate fix. |
| 2026-12-05 | Test seeds 40,000–40,299 reserved for B1. | Fresh in `task_wrapper` (registry checked; spent ranges are 20,000–20,599, 30,000–30,599, 31,000–31,099). |
| 2026-12-05 | B2 approved: our reward with success-first order (2M success only, then 2M `c1w0t4`). | The user: "Yes, run B2". Order fixed the same collapse in the reach study and does not depend on the task. |
| 2026-12-05 | Round 1 sets every cost to 0, including the route penalty. | It is the reach study's success-only round; a route violation still ends the episode, as a crash does. |
| 2026-12-05 | The learning rate is split at its 2M value: 3e-5 → 2e-5, then 2e-5 → 1e-5. | B2 then has B1's learning rate at every step, so order is the only change. |
| 2026-12-05 | `train.py` accepts `--config-from` with `--init-model`. | Round 2 needs round 1's weights with `ours`'s reward; a warm start could only keep its source's reward. Earlier command lines are unchanged. |
| 2026-12-05 | Test seeds 41,000–41,299 reserved for B2, and B1's 10 final models are tested on them too. | Fresh in `task_wrapper` (registry and code checked). One fresh set for one decision, paired by episode as well as by seed. |
| 2026-12-05 | B2 result: our reward with success-first order is adopted as Track B's reward. | Bar met: B2 − his +20.9 [+3.6, +38.3] (lower bound above −5), B2 − B1 `ours` +36.5 [+24.2, +48.7]. |
| 2026-12-05 | The BACK-after-RIGHT crashes are a policy failure (drop-back), not a task-sequence issue; nothing goes to Track A. | Replays to the switch: the policy steers into the car beside it; braking or holding course avoids the crash every time. (Corrects the first reading, which blamed the task sequence.) |
| 2026-12-05 | Proposed B3: practice starts in round 1 (not run, awaiting approval). | B2's failure is a skill 3 of 5 seeds never found (dropping back); practice starts were the reach study's fix for such a skill, and the start rule does not depend on the task. |
| 2026-12-05 | B3 designed (the user: "Yes, design B3"): practice starts in round 1, probability 0.5, offset −40..+40 m from the car, any lane, at the car's speed, never within 10 m in its lane. | It is the one change against B2. The rule does not depend on the task, covers every slot's position, and puts ego ahead of its slot in 28% of practice starts (0% naturally). Values fixed before the run, not tuned. |
| 2026-12-05 | Practice starts are training-only: `evaluate()` removes them, so monitoring and tests start naturally. | Monitoring curves and test results stay comparable with B1 and B2. |
| 2026-12-05 | Test seeds 42,000–42,299 reserved for B3, with B2's and B1 `his`'s final models retested on them. | Fresh in `task_wrapper` (registry checked; 42,000 appears only in reach-study files, a different environment). |
| 2026-12-05 | B3 launched (the user: "Yes, run B3"). | Design and tests committed first (54755573). |
| 2026-12-06 | B3 result: practice starts in round 1 are adopted into Track B's recipe; B3 is the new reference. | Bar met: B3 − B2 +19.9 [+4.6, +35.2], lower bound above 0, 4 of 5 seeds. Crashes −15.9 points but not significant, so no safety gain is claimed. |
| 2026-12-06 | Crossing to the other side of the car and BACK from beside it are policy failures; nothing goes to Track A. | 433 of 433 crossing attempts crash in every arm, yet a scripted driver completes the task from all 12 switch states tried. The placement probe shows the one-sided BACK failure depends on the side, not on the previous task. |
| 2026-12-06 | Training-curve windows are (k·w, (k+1)·w] in `compare.py`. | An episode ending exactly at the last step made a one-episode window and a false spike at 4M. Only the figures change (B1 and B2 redrawn; tables identical). |
| 2026-12-06 | Test seeds 42,000–42,299 spent. | Used once, for B3's decision. |
| 2026-12-06 | Proposed B4: practice starts where a task ends (not designed, awaiting approval). | The largest remaining failure is the hand-over from beside the car; a task-end placement gives about 4 times B3's hand-over practice and still ignores the active task. |
| 2026-12-07 | B4 approved and designed (the user: "yes" to designing and running it): round 1's practice starts at a dynamic task's end pose (uniform over six, ±5 m, car's speed, probability 0.5). | One change against B3. Beside-the-car starts 33.3% against 9.6%. Matches a DFA's switch points. Values fixed before the run. |
| 2026-12-07 | Test seeds 43,000–43,299 reserved for B4, with B3's and B1 `his`'s final models retested on them. | Fresh in `task_wrapper` (registry checked). |
| 2026-12-07 | Added `checks/practice_share.py` and a note to B4, after launch and before any result; B4's predictions and bar are unchanged. | The user asked to record it. It shows how much transition practice training already gives, which bears on reading B4's crossing result. Read-only; no test seeds used. |
| 2026-12-07 | Test seeds 43,000–43,299 spent. | Used once, for B4's decision. |
| 2026-12-07 | B4's task-end placement not adopted; B3 stays Track B's recipe. | All six −2.9 [−9.0, +3.2] against B3 (bar: lower bound above −5) and neither hand-over measure moved (crossing 0 of 249; BACK from beside on one side per seed). |
| 2026-12-07 | Added `checks/handover.py sampled` and ran it after the test, labelled as a diagnosis. | The MetaDrive runs found LEFT↔RIGHT fails only with deterministic actions; here it fails with sampled actions too (0 of 7,030). |
| 2026-12-07 | Proposed B5 (not designed, awaiting approval): the first task of a practice episode at a LEFT or RIGHT end is the far side or BACK. | The pre-registered rule asks for a diagnosis when neither mechanism moves; the diagnosis shows a lane-change habit that the rare crossing attempts never correct. |
