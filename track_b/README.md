# Track B: rewards and conditioning on the shared baseline

Henry's track of the team plan (MetaDrive-style rewards, progress conditioning, cross-check on the 20/80 mix,
reward docs). Every run uses the shared baseline in [`../SHARED_BASELINE.md`](../SHARED_BASELINE.md):
Marcos's `task_wrapper/` environment and training script, one changed setting per comparison, 5 paired
training seeds, and a fresh test range used once.

Running log, bars and decisions: [`EXPERIMENT_NOTES.md`](EXPERIMENT_NOTES.md).

## Question of the first comparison (B1)

Does **our reward function** — the reach study's adopted `c1w0t4`: +1 per task, −1 per crash, −0.004 per
decision, nothing else — learn Marcos's mixed 6-task scenario as well as **his reward** (±50 plus six shaping
terms), when everything else is his from-scratch setting?

## Question of the second comparison (B2)

Does **training order** fix B1's collapse? B2 trains our reward success first: round 1 pays only for
completed tasks for 2M steps ([`configs/success_only.json`](configs/success_only.json)), round 2 continues from that
policy with our full reward for 2M steps. It is compared, seed by seed, with B1's `ours` (the order alone) and
B1's `his` (our whole recipe against his), all tested on the same fresh episodes (41,000–41,299).

## Question of the third comparison (B3; designed, not run)

Does **practising from next to the car** teach B2's missing skill, dropping back behind a car? B3 is B2 with one
change: half of round 1's episodes start with ego moved to a uniform spot −40..+40 m from its car, in any lane, at
the car's speed ([`configs/mixed_tasks_practice.json`](configs/mixed_tasks_practice.json)). The rule ignores
the task. Monitoring and tests always use the natural start. Compared seed by seed with B2 (and B1's `his` for
reference) on fresh episodes 42,000–42,299.

## Environment and reward

- **Scenario:** `task_wrapper.mixed_goals.MixedGoalSampledTaskEnv` with
  [`../task_wrapper/mixed_tasks.json`](../task_wrapper/mixed_tasks.json): one constant-speed car on 3 lanes;
  6 tasks per episode drawn uniformly with replacement from FRONT, BACK, LEFT, RIGHT, PASS LEFT, PASS RIGHT;
  STATIC goals in 20% of draws; 20 s per task; 88 inputs.
- **Rewards** (from [`configs/`](configs/); only `reward_weights` differs between the two files):

| Term | `his` | `ours` |
|---|---:|---:|
| goal, per completed task | +50 | +1 |
| collision | −50 | −1 |
| time, per decision (0.1 s) | −0.05 | −0.004 |
| PASS route violation | −50 | −1 |
| progress, hold, timeout, route_progress, tracking | 0.1, 0.2, 10, 0.5, 0.05 | 0 |

## How to run

Use the repository's `.venv` (see the notes for the version check), from the repository root, with
`PYTHONPATH=.`:

```
python track_b/run_arms.py --stage b1            # launches the 10 training runs in the background
python track_b/run_arms.py --stage b1 --status   # progress of each run
python track_b/test.py --stage b1                # 300 fresh test episodes per final model (seeds 40,000-40,299)
python track_b/compare.py --stage b1             # paired table and learning curves
```

B2 uses the same commands with `--stage b2`. The launcher starts each round-2 run as soon as its own seed's
round 1 has trained (stages.py `rounds`), and `test.py --stage b2` tests B2's final models together with B1's.
B3 likewise uses `--stage b3`; its round 1 takes the practice task file from stages.py (`rounds.r1.task_distribution`).

Training runs land in `task_wrapper/results/trackb_b1_*` and `task_wrapper/models/trackb_b1_*` (Marcos's
layout); launch records and logs in `results/b1/`.

**Read-only checks of the current recipe** (2026-12-04, section "Checks of the current recipe" in
`SHARED_BASELINE.md`): [`checks/`](checks/).
- `reward_check.py probe|breakdown <out.json>`: gradient norms and clip factor; return by reward term.
- `obs_check.py collect <obs.npz>` then `obs_check.py analyse <obs.npz> <out.json>`: redundancy and reliance.

## Results

**B2 (2026-12-05):** our reward trained success first beat Marcos's, and is adopted as Track B's reward.
- All six tasks: 36.7% against 15.8% for his and 0.3% for B1's `ours`, on 300 fresh test episodes (seeds 41,000–41,299).
- Against his: +20.9 points [+3.6, +38.3], ahead on 5 of 5 seeds. Against B1's `ours`: +36.5 [+24.2, +48.7].
- It attempts every task (10.7% timeouts against 54.4%) and crashes more (52.6% against 29.8%). Most of the extra
  crashes are BACK after another task, where ego must drop back behind its car: 2 of 5 seeds learned it, 3 did not.

Proposed next (B3, needs approval): practice starts in round 1. Details:
[`EXPERIMENT_NOTES.md`](EXPERIMENT_NOTES.md); table: [`results/b2/comparison.md`](results/b2/comparison.md);
curves: [`results/b2/learning_curves.png`](results/b2/learning_curves.png); failures per task:
`python -B track_b/checks/task_outcomes.py --stage b2` ([`results/b2/task_outcomes.json`](results/b2/task_outcomes.json)).

**B1 (2026-12-05):** our reward function lost to Marcos's.
- All six tasks: 0.6% against 16.5% of 300 fresh test episodes (seeds 40,000–40,299).
- Paired difference −15.9 points, 95% interval [−23.1, −8.8], over 5 seeds.
- From scratch it collapsed into waiting (over 90% timeouts in training), as the reach study's B1 did.

Next was B2 (above): our reward with the reach study's success-first training order. Details:
[`EXPERIMENT_NOTES.md`](EXPERIMENT_NOTES.md); table: [`results/b1/comparison.md`](results/b1/comparison.md);
curves: [`results/b1/learning_curves.png`](results/b1/learning_curves.png).
