# Which parts of MDPPO make it learn?

**Status (2026-12-11):** designed; screen launched the same day.

## Why

MDPPO (crosscheck's `mdppo`: RLlib 2.2's PPO loss and defaults) scored 100% on the one-goal cross-check where the
Stable-Baselines3 settings scored 93% (Marcos's reward) and 76% (Henry's reward, success first). It also trained
`traffic_tasks`. But it differs from the settings Track B and task_wrapper used (`--hyperparameters conservative`) in
twelve places at once, so nobody knows which of them matter. Two earlier results disagree (Track B: Henry's reward
far ahead of Marcos's; cross-check: the reverse), and the PPO settings are the largest difference between them.
Knowing which parts matter decides which PPO settings the reward comparison (question 2) and the curriculum
comparison (question 3) should use.

## Setup (the same in every arm)

- Environment: `traffic_tasks` with the fixed sampler of branch `traffic-tasks-sampler` (exact 20/80 task mix,
  every task checked finishable by the scripted driver). 3-8 cars, one task after another, ends on a crash or a timeout.
- Reward: `traffic_tasks/settings.json` (Marcos's: +1 per task, -1 crash, -0.5 timeout, small shaping).
- Network: 256x256 actor and critic, task embedding, as `mdppo`. 5 environments. 88 inputs.
- Budget: 2M decisions per run (a screen; see below). Seeds 7, 107, 207 (paired across arms).
- Monitoring during training: seeds 10,000-10,049 every 500k decisions (learning curves only).

## Arms (`arms.py`)

Leave one out: each `no_<part>` is MDPPO with one part set back to the conservative value. A drop shows the part is
needed in MDPPO; it does not show the part would help on its own.

| Part | MDPPO | Conservative |
|---|---|---|
| learning rate | 3e-4, constant | 3e-5 falling linearly to 1e-5 |
| decisions per update | 20,000 (4,000 x 5) | 4,000 (800 x 5) |
| minibatch | 256 | 500 |
| passes over each update | 10 | 3 |
| discount | 0.99 | 0.995 |
| policy clip | 0.3 | 0.1 |
| entropy bonus | 0 | 0.01 |
| value-loss weight | 1.0 | 0.5 |
| gradient-norm clip | none | 0.5 |
| KL control | adaptive penalty (0.2, target 0.01) | none; stop the update when KL > 0.015 |
| value loss | clipped at 10 per sample | not clipped |
| dropout | 0.05 | 0 |

Plus `mdppo` (nothing set back) and `conservative` (all twelve set back): 14 arms x 3 seeds = 42 runs.

## Test

Final model only, deterministic actions, 200 episodes on seeds 150,000-150,199 (unused anywhere in the repository,
checked 2026-12-11), each stopped after 10 finished tasks. Every arm sees the same 200 episodes.

- Primary: tasks finished per episode (0-10).
- Also: crashes per attempted task, timeouts.
- Comparison: arm minus `mdppo`, paired by training seed; mean and range over the 3 seeds.

## Predictions (written before the runs)

1. `conservative` is far below `mdppo` at 2M (the conservative learning rate is 10x smaller).
2. The largest single drops come from `no_learning_rate` and `no_epochs` (how far each update moves the policy).
   `no_rollout` may also drop (more, noisier updates).
3. `no_dropout`, `no_gamma`, `no_minibatch` and `no_value_weight` change little (within 0.5 task).
4. `no_grad_clip` is small here: the reward is already scaled to about +-1, so the 0.5 clip rarely binds (it did with
   the +-50 reward in Track B).

## Decision rule

A part counts as **needed** if removing it lowers tasks per episode by at least 1.0 on all 3 seeds. The screen is
short (2M of the 10M MDPPO trained with) and has 3 seeds, so it only sorts the parts. Needed parts, and any that are
unclear, go to a confirmation round with 5 seeds and a longer budget, on a new test range, which is designed after
the screen and agreed first.

## Results (2026-12-12)

All 42 runs trained to 2M decisions with exit 0, and all were tested on the same 200 episodes. Full table:
`results/screen.md` (and `screen.json`).

| Arm | Tasks per episode | Per seed (7, 107, 207) | Minus mdppo, mean [seed range] | Timeout |
|---|---|---|---|---|
| no_minibatch | 6.31 | 6.09, 6.43, 6.41 | +0.58 [-0.33, +1.25] | 13% |
| no_clip | 5.89 | 6.16, 5.86, 5.65 | +0.16 [-0.26, +0.67] | 23% |
| no_grad_clip | 5.85 | 4.96, 6.00, 6.59 | +0.12 [-1.46, +1.01] | 21% |
| **mdppo** | **5.73** | 6.42, 5.18, 5.58 | 0 | 25% |
| no_value_clip | 5.72 | 6.10, 5.66, 5.40 | -0.01 [-0.32, +0.48] | 23% |
| no_entropy | 5.69 | 5.74, 5.12, 6.21 | -0.04 [-0.68, +0.62] | 29% |
| no_value_weight | 5.49 | 5.03, 5.36, 6.08 | -0.24 [-1.39, +0.50] | 30% |
| no_dropout | 5.18 | 4.74, 5.45, 5.37 | -0.54 [-1.68, +0.27] | 26% |
| no_gamma | 4.69 | 4.93, 5.90, 3.25 | -1.03 [-2.33, +0.72] | 43% |
| no_rollout | 4.45 | 3.98, 4.11, 5.25 | -1.28 [-2.44, -0.33] | 40% |
| no_epochs | 3.71 | 2.19, 5.33, 3.60 | -2.02 [-4.23, +0.15] | 50% |
| no_learning_rate | 1.93 | 1.77, 1.87, 2.13 | -3.80 [-4.64, -3.31] | 62% |
| conservative | 1.23 | 0.20, 1.51, 1.97 | -4.50 [-6.21, -3.61] | 64% |
| no_kl_control | 0.19 | 0.17, 0.20, 0.19 | -5.54 [-6.25, -4.98] | 90% |

Crash per attempted task stays at 5.5-7.8% for every arm except the three weakest (9-15%); the weak arms fail
mostly by running out of time, not by crashing.

### By the decision rule

- **Needed** (drop >= 1.0 on all 3 seeds): `learning_rate`, `kl_control`.
- **Unclear** (mean drop >= 0.5 but not on every seed): `epochs`, `rollout`, `gamma`, `dropout`.
- **Not needed at 2M**: `minibatch`, `clip`, `grad_clip`, `value_clip`, `entropy`, `value_weight`.

### Predictions, checked

1. Right: `conservative` 1.23 vs 5.73.
2. Partly right: `no_learning_rate` is the largest single drop among the parts I predicted; `no_epochs` and
   `no_rollout` drop but not on every seed. Not predicted: `no_kl_control` is the worst arm of all.
3. Partly wrong: `no_value_weight` is within 0.5, but `no_minibatch` (+0.58) and `no_dropout` (-0.54) are just
   outside, and `no_gamma` drops by 1.0.
4. Right: `no_grad_clip` changes nothing on average (seed spread -1.46 to +1.01).

### Checked for setting errors

- `no_kl_control` is not a bug, but it does not measure "the KL penalty". With mdppo's learning rate 3e-4 the KL
  passes the 0.015 stop on every update (stopped_early = 1.00 on all 99 updates, all 3 seeds), so the update ends
  after about 1.3 of its 10 passes (128-138 passes in total vs 990 for mdppo). The arm really measures "Track B's
  early stop at mdppo's step size", which cuts training far more than `no_epochs` (3 passes). In `conservative`
  and in Track B the stop never fired (KL near 0 at learning rate 1e-5), so there it was inactive.
- `conservative` ends with KL near 0.0000: at 1e-5 the policy has almost stopped moving by 2M.
- Seed spread is large even for `mdppo` (5.18-6.42), so 3 seeds can only separate effects bigger than about 1 task.

### What this says about the Track B vs MDPPO gap

The step size explains most of it: Track B's learning rate alone costs 3.8 of the 4.5 tasks lost by all twelve
settings together. Seven of the twelve settings do not matter at this budget.

### Proposed confirmation round (not run; to be agreed first)

- Arms: `mdppo`, `no_learning_rate`, `no_epochs`, `no_rollout`, `no_gamma`, `no_dropout`, plus a new
  `no_kl_penalty` arm (kl_coeff 0, no early stop) that removes only the penalty, replacing the confounded
  `no_kl_control`.
- 5 seeds (new training seeds), 4M decisions, new test range of 300 episodes.
- Same rule (drop >= 1.0 on all seeds); report paired mean and range.

## Confirmation round (agreed by Henry 2026-12-13; written before the runs)

`python -B -m ppo_parts.run train --round confirm --parallel 4`, then `test` and `compare` with `--round confirm`.

- Arms: `mdppo`, `no_learning_rate`, `no_epochs`, `no_rollout`, `no_gamma`, `no_dropout`, and `no_kl_penalty`
  (kl_coeff 0, nothing else; it replaces the confounded `no_kl_control`).
- New training seeds 1007, 1107, 1207, 1307, 1407; 4M decisions; runs named `pc_<arm>_seed<seed>`.
- New test range: 300 episodes on seeds 151,000-151,299, used once. Same measures as the screen.
- Rule: a part is **needed** if removing it lowers tasks per episode by >= 1.0 on all 5 seeds; **not needed** if the
  mean drop is below 0.5; otherwise **small**. Results go to `results_confirm/confirm.md`.

Predictions:
1. `no_learning_rate` stays needed (drop of 3 or more).
2. `no_kl_penalty` changes little (within 0.5): in the screen the KL arm's collapse came from the early stop.
3. `no_epochs` is needed or small; at 4M the gap may shrink as slower settings catch up.
4. `no_gamma`, `no_rollout` and `no_dropout` are small or not needed.

## Confirmation round results (2026-12-15)

5 seeds (1007-1407), 4M decisions, test seeds 151000-151299, all 35 runs trained and tested. Table: `results_confirm/confirm.md`.
Per-seed drop vs `mdppo` (5.96, 6.62, 5.39, 6.70, 6.66 tasks per episode):

| Arm | Mean drop | Per-seed drop | Rule verdict | Prediction |
|---|---|---|---|---|
| no_learning_rate | -2.50 | -2.08 -2.52 -2.25 -3.15 -2.52 | needed (>=1.0 on all 5) | needed: held |
| no_dropout | -1.49 | -1.17 -1.24 -0.50 -2.67 -1.85 | small (one seed -0.50) | small: wrong in spirit, all 5 seeds drop, mean 1.5 |
| no_epochs | -1.22 | -0.65 -1.02 -0.74 -2.40 -1.27 | small | needed or small: held |
| no_gamma | -0.64 | -0.64 -0.37 +0.04 -0.58 -1.65 | small | small: held |
| no_kl_penalty | -0.55 | +0.28 -2.15 +1.50 -1.83 -0.57 | small (mean just over 0.5) | within 0.5: just missed |
| no_rollout | -0.39 | +0.15 -0.30 -0.63 -0.62 -0.55 | not needed (<0.5) | small: close |

Reading:
- Learning rate is the one setting that is needed beyond doubt.
- Epochs and dropout hurt on every seed (1.2-1.5 tasks on average), they just miss the strict "1.0 on all 5" bar.
  Dropout matters more than the 2M screen suggested (-0.54 there).
- Without the KL penalty the mean barely moves but results swing by seed (-2.2 to +1.5): it is a stabiliser.
- Rollout size matters little at 4M decisions (-1.28 in the 2M screen): the bigger update mostly speeds early learning.
- Setting changes that hurt mainly raise timeouts (14.6% -> 30-47%); crash rates stay 5-8%.
