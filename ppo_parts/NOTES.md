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
