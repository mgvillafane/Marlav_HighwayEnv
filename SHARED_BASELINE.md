# Shared baseline: proposal for sync milestones 1–3

**Status: proposed by Henry on 2026-12-03, not agreed yet.** Marcos, please mark each numbered decision
*agree* or *change* (a PR comment on the line is enough). Once agreed, this file becomes the
"Repositories & Branches" and "Observation Space" parts of the Design Decisions doc (task-split plan, section 3),
and every long run from then on follows it.

## In short

Use Marcos's `task_wrapper/` line on `main` as the single baseline for every Track A and Track B run:
its environment, task sampling, observation and log files. Run it under the reach study's comparison rules:
several paired training seeds per arm, one changed setting per comparison, and fresh test episodes used once.
The reach study (`baseline_dynamic_reach/`) is frozen as a finished side study. Its findings go into the
design doc, and two of its tools are reused: the feasibility checker and the paired-seed statistics.

## The two lines today

Both build on the same `DynamicGoalHighwayEnv` (`baseline_dynamic_waypoint/environment.py`).

| | `task_wrapper/` (Marcos, Track A) | `baseline_dynamic_reach/` (Henry, Steps 1–10c) |
|---|---|---|
| Traffic | 1 car, centre lane, constant speed | 8 cars, IDM, 12–17 m/s |
| Tasks | FRONT, BACK, LEFT, RIGHT, PASS LEFT, PASS RIGHT; STATIC in 20% of draws (mixed run) | FRONT, BACK, LEFT, RIGHT |
| Goals per episode | 6, drawn one at a time, no reset between goals | 1 (chains of goals were only evaluated, never trained) |
| Ego target speeds | 5–25 m/s in the random-task runs | 10–25 m/s |
| Hold | 0.5 s for slots, 0.1 s for PASS, none for STATIC | 1.0 s (Step 10c) |
| Observation | 88 inputs: 81 raw numbers, with the task token turned into an 8-number learned embedding | 53 inputs |
| Feasibility check | Before launch, a scripted driver checks fixed task-pair cases (72 or 216) at chosen states | Every test goal is checked in its own state (`feasibility.py`) |
| Training seeds per arm | 1 (seed 7) | 8, paired across arms |
| Final test | 300 episodes (20,000–20,299) | 500 episodes, a new range for each test |
| Files per run | `run.json`, `training_episodes.csv`, `task_events.jsonl`, TensorBoard | `run.json`, `training_episodes.csv`, `progress.csv`, `training_curves.png` |
| Best result so far | 14.7% of episodes complete all 6 tasks (random tasks, 4M steps) | 89.3% single-goal success with a 1 s hold; success falls after the first goal of a chain |

The reach study's 53 inputs are a subset, by name, of the 88: `vehicles` 35, `anchor` 4, `goal_delta` 2,
`desired_goal` 2, `achieved_goal` 2, `hold_progress` 1, `slot_error` 3 and 4 of the 5 `slot` entries.
The 35 extra numbers are `navigation` 16, the STATIC `slot` entry 1, `task_progress` 6, `passing_route` 2,
`task_budget` 2 and the 8-number task embedding (listed on 2026-12-03 from the built environments).

## How the two lines were judged

The criteria are listed by weight. The first two decide which environment we use. The next two decide how we
run comparisons. The fifth is the main thing the chosen environment lacks.

| # | Criterion | Better line | Evidence |
|---|---|---|---|
| 1 | Runs the experiments in the team plan | `task_wrapper` | The 20/80 static mix, the STATIC flag and the PASS tasks exist only there. Track B's cross-check is defined on that mix. |
| 2 | Close to the end goal: one policy that follows a sequence of tasks (a DFA) without resets | `task_wrapper` | It trains on task sequences, with the current task as an input. The reach study showed that single-goal training does not carry over to sequences. From goal 1 to goals 2–5, success falls by 0.45 (new car), 0.39 (same car) and 0.65 (origin kept), all with p < 0.001. Yet 97% of those later goals are feasible. |
| 3 | Comparisons we can trust | reach-study rules | Same recipe, 8 seeds: single-seed success ranged 77–95% (scratch) and 72–96% (fine-tune). One seed pair alone would have reported "scratch beats fine-tune by 23 points". The 8-seed paired result was +3.8 points for fine-tune (95% interval −6.4 to +13.9), which is inconclusive. Also, the mixed run changes the static mix, the learning rate and gamma at once, so its result cannot be credited to the static mix alone. |
| 4 | Every sampled task is achievable | reach-study method | Checking fixed task pairs at chosen states proves only those cases. A per-episode check labels each test task in the state it actually starts from. With one car and 5–25 m/s, infeasible tasks should be rare, but that should be measured rather than assumed. |
| 5 | Realistic traffic | reach study | 8 cars against 1. On chained goals, 58% of the reach model's crashes on goals 2–5 hit a car that was neither the old nor the new anchor. A one-car scene cannot teach that. |
| 6 | Cost per run | `task_wrapper` | 4M steps in 3.1 h on 4 environments (Marcos's random-task scratch run). |

## Decisions to agree

### Milestone 1: base branch and logging

| # | Decision | Proposal | Why |
|---|---|---|---|
| 1.1 | Repository and branch | `main` of `mgvillafane/Marlav_HighwayEnv`. New work starts on a branch from `main` and returns by PR. | One source of truth. The reach study is already on `main` (PR #4, 2026-12-03). That merged code was tested the same day: no file had changed on both sides, and the reach tests (90) and `task_wrapper` tests (49) all pass. |
| 1.2 | Environment code | `task_wrapper/` (`task_distribution.py`, `mixed_goals.py`), settings in `task_wrapper/mixed_tasks.json` | Criteria 1 and 2 |
| 1.3 | Python environment | `task_wrapper/.venv`, built from `task_wrapper/requirements-training.txt` | Pinned, and already used for Marcos's runs |
| 1.4 | Training seeds | 5 seeds per arm, the same 5 in every arm (3 when compute is short). Report each comparison as the paired difference with its 95% interval. | Criterion 3. Roughly 5 × 3.1 h per 4M-step arm, run in parallel where cores allow. |
| 1.5 | One change per comparison | An arm differs from its control in exactly one setting, recorded in `run.json` as `iv`, `iv_value` and `control_run`. | Criterion 3. Without this, a result cannot be credited to a cause. |
| 1.6 | Evaluation during training | Every 250k steps on the 100 monitoring seeds 10,000–10,099. These pick checkpoints and draw curves only; they are never the final result. | Marcos's current practice |
| 1.7 | Final test | 300 episodes per policy on a fresh seed range, used once and logged in the seed registry below. The final checkpoint is the headline; the monitoring-selected one is reported beside it. | In Marcos's 2026-12-03 test the final model beat the monitoring-selected one (14.7% against 10.3%). |
| 1.8 | Learning curves | x axis: environment steps of this run (a fine-tune states its source's steps in the caption). One panel each: all-six success, success per drawn task (by task, and static against dynamic), collision, timeout, mean tasks completed. Training curves use 100k-step windows of `training_episodes.csv`; monitoring curves use the evaluation points. One plotting script for both tracks. | Both lines already log these fields. |
| 1.9 | Files per run | Marcos's set (`run.json`, `training_episodes.csv`, `task_events.jsonl`, TensorBoard), plus the three `run.json` fields in 1.5 | No new format to maintain |

### Milestone 2: task sampling

| # | Decision | Proposal | Why |
|---|---|---|---|
| 2.1 | One task distribution | Marcos's `mixed_tasks.json`: uniform draws with replacement over the 6 tasks, 6 tasks per episode, 20 s each, STATIC in 20% of draws. Every run uses it unchanged unless it is that run's one change. | Milestone 2: all later runs see exactly the same tasks |
| 2.2 | The reach study's `slot_first` sampler | Stays in `baseline_dynamic_waypoint/environment.py`, off by default, for the reach study only. | It changes nothing unless switched on; all `task_wrapper` tests pass with it in place. |
| 2.3 | Feasibility labels on test sets | Keep the launch-time pair checks. Add a per-episode label to each final test set, adapting `baseline_dynamic_reach/feasibility.py` (scripted plans, then a search on copies of the environment). Report per-task success on feasible tasks too. | Criterion 4. This is Track A's call: recommended before the mid-point check-in, not blocking. |

### Milestone 3: observation and pretrained weights

| # | Decision | Proposal | Why |
|---|---|---|---|
| 3.1 | Observation layout | The 88 inputs listed above | Already implemented and tested |
| 3.2 | STATIC flag | The 5th entry of the `slot` one-hot (front, back, left, right, static) | Marcos's design; old slot columns keep their meaning |
| 3.3 | Loading pretrained weights | Match inputs by name: copy matching columns, start new columns at zero, keep the old embedding rows. Before training, check that action probabilities and values are unchanged (`task_wrapper/transfer.py` does this). | The reach study used the same rule when it went from 53 to 55 inputs. |
| 3.4 | What Track B's "progress conditioning" means | `task_budget` (fraction of tasks completed, time left on the current task) is already an input. Proposal: Track B's ablation trains with this input as it is against with it zeroed from the start, on 5 seeds, with nothing else changed. | **Marcos to confirm** that this matches the plan's meaning. |

## Checks of the current recipe (2026-12-04)

These are read-only checks of Marcos's latest model, `ppo_mixed_static20_dynamic80_continue_seed7_3m` (seed 7, 10.5M
steps), on the monitoring seeds. Nothing was retrained. Scripts and raw numbers are in
[`track_b/checks/`](track_b/checks/). Items 4.1–4.3 are about the reward, which Track B's first comparison
(B1, [`track_b/`](track_b/)) tests as a whole: our reward function against this one, on this setting.

| # | Finding | Evidence | Proposed handling |
|---|---|---|---|
| 4.1 | **The reward scale throttles learning** | Rewards are ±50, with no normalization and one gradient clip (0.5) over the policy and value networks together. In a probe rollout the value-loss gradient is 527 against 0.37 for the policy, so every minibatch is scaled by about 0.001. The shared task embedding gets 74 (value) against 0.03 (policy). His logged update KL is 1e-5 to 6e-4, and the 3M continuation moved monitoring success from 54% to 54.7%. With every reward ×0.02, the clip factor would be 0.49. | B1 tests our whole reward function (±1 scale, no shaping) against this one. |
| 4.2 | **Task timeouts are bootstrapped** | A task timeout ends the episode but returns `truncated=True`, so SB3 adds γ·V(s_T) to the −10 penalty. The resulting training targets were about −155 to −190. This affects 0–1% of recent training episodes. | Return `terminated=True` on a task deadline and keep `truncated` for the native time limit. This goes in a separate bug-fix PR; B1 leaves it unchanged in both arms. |
| 4.3 | **Shaping is about a third of the return** | Over 50 monitoring episodes, `route_progress` adds about +99 per episode. Crash episodes still net +181. `progress` and `route_progress` are undiscounted differences whose potential is not zeroed when an episode ends, so they can change which policy is best. | B1's `ours` arm drops them, together with every other shaping term. |
| 4.4 | **The observation is mostly redundant** | Over 200 rollouts (43,398 states, seeds 10,000–10,199), about 32 of the 88 inputs are independent (rank 34; 22 directions hold 99% of the variance). **27 never change:** 25 padding numbers for absent cars 2–6, two presence flags, and the unused "done" flag. **About 29 are linear copies:** `anchor` equals the traffic car's row in `vehicles`; with the car fixed in the centre lane, ego's and the car's lateral inputs mirror each other; `achieved_goal` = `desired_goal` − `goal_delta`; and the task is written four ways (`slot`, `task_progress`, `passing_route` and the embedding, 21 numbers for 7 tasks). The actor relies mostly on `slot_error`, `navigation` and the task token: shuffling each changes 50%, 50% and 31% of actions. Shuffling the padding changes 0%. | **Keep** the padding: traffic will use it. **Leave** the copies. **For Track A:** test dropping the episode-origin inputs (`desired_goal`, `achieved_goal`, ego x in `vehicles`) while keeping `goal_delta`. They measure distance driven since the episode began, which means nothing for a task defined relative to a car. They already reach 3.8, and ego x is clipped at 200 m in 55% of states, so longer task sequences will push them outside the trained range. |
| 4.5 | **`task_budget` drives the critic, not the actor** | Shuffling it changes 1.3% of actions but moves the value by 42 (value sd 50). | For decision 3.4: zeroing it would mostly change the critic. |

## What happens to the reach study

- **Frozen** since it reached `main` in PR #4: no more training in its environment.
- **Findings for the design doc:**
  - A 1 s hold is learned from scratch (85.5%) and by fine-tuning (89.3%), against 22.0% zero-shot.
  - Fine-tune against scratch is inconclusive.
  - Single-goal training does not carry over to sequences.
  - 97% of chained goals are feasible, so the failure is the policy's, not the tasks'.
  - See `baseline_dynamic_reach/EXPERIMENT_NOTES.md`, Steps 9–10.
- **Dropped:** its proposed next step, training on chains of goals in its own environment. `task_wrapper` already trains on sequences.
- **Reused as tools:** `feasibility.py` (decision 2.3) and the paired-seed statistics in `grid.py` (decision 1.4).

## Later (next semester): traffic

Real traffic is the main gap of the agreed baseline (criterion 5). It should be tested as one change on that
baseline: 1 car → highway traffic, for example the reach study's 8 cars. Run it after the mid-point check-in.

## Seed registry

A seed names one episode of one environment, so ranges can clash only within the same environment.
Add a row before using a new range.

| Environment | Seeds | Use | Status |
|---|---|---|---|
| `task_wrapper` | 10,000–10,099 | Monitoring during training | Reused by design |
| `task_wrapper` | 10,100–10,199 | Read-only observation check (2026-12-04, section 4.4) | Diagnostic only, never a test |
| `task_wrapper` | 20,000–20,599 | Sequence-run held-out sets, fixed-plan test, random-task final test (documentation section 8) | Spent |
| `task_wrapper` | 30,000–30,599 | Random-task test of the fixed-plan model; mixed runs' 300-episode tests | Spent |
| `task_wrapper` | 31,000–31,099 | Mixed runs' static-only and dynamic-only tests | Spent |
| `task_wrapper` | 40,000–40,299 | Track B B1 final test, 300 episodes per policy | Spent 2026-12-05 |
| `task_wrapper` | 41,000–41,299 | Track B B2 final test: B2's 5 final models and B1's 10, 300 episodes per policy | Spent 2026-12-05 |
| `task_wrapper` | 42,000–42,299 | Track B B3 final test: B3's 5 final models, B2's 5 and B1 `his`'s 5, 300 episodes per policy | Spent 2026-12-06 |
| `task_wrapper` | 43,000–43,299 | Track B B4 final test: B4's 5 final models, B3's 5 and B1 `his`'s 5, 300 episodes per policy | Reserved 2026-12-07 |
| reach | 10,000–11,999 | Fixed evaluation set and Step 10 diagnostics | Spent |
| reach | 50,000–50,499; 60,000–60,499; 80,000–80,499 | Final tests (Steps 8d, 8f, 10c) | Spent |
| reach | 70,000–70,499; 81,000–81,499 | Chain tests (Steps 9, 10c) | Spent |
| reach | 90,000–91,999 | Envelope check (Step 9) | Spent |

## Found while checking the merge (2026-12-03)

Two tests in `baseline_dynamic_waypoint/test_environment.py` fail on `main`, on `reach-step7` and on their common
ancestor `5fd362ff`, so they are older than both lines:
- `test_scripted_driver_can_hold_every_slot_for_five_seconds` ("Scripted driver never held front");
- `test_shaping_terms_telescope_and_sum_to_the_reward`.

They should be fixed or retired before anyone relies on them.
