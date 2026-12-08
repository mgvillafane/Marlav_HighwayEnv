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

## Question of the third comparison (B3)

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
- `task_outcomes.py --stage <stage>`: per-task outcomes on a stage's test, and BACK by the task before it.
- `handover.py table|placed|feasible|sampled`: what happens when a task ends beside the car and the next target lies across
  or behind it (per-side tables, a placement probe, scripted plans that test feasibility, and `sampled`: the
  crossing driven with sampled instead of deterministic actions).
- `practice_share.py`: where training task attempts start (an episode's start, or where the task before ended),
  crossings in training and at monitoring checkpoints, and how many six-task lists hold a crossing
  ([`results/practice_share.md`](results/practice_share.md)).

## Results

**B4 (2026-12-07):** placing round 1's practice starts where a task ends did not beat B3; not adopted, B3 stays the
recipe.
- All six tasks: 53.4% against 56.3% for B3 and 13.2% for Marcos's reward, on 300 fresh test episodes (seeds
  43,000–43,299). Against B3: −2.9 points [−9.0, +3.2], ahead on 2 of 5 seeds.
- Neither hand-over moved: crossing LEFT↔RIGHT 0 of 249 (B3 0 of 261), and BACK from beside the car still works on
  one side per seed. Round 1 learned faster (monitoring 49% against 41%), but the gap closed in round 2.
- Diagnosis: crossings fail with sampled actions too (0 of 7,030 tries over 15 models). At the switch the policy puts
  64–90% on changing lane toward the target, into the car.

Proposed next (B5, needs approval): practise the failing hand-overs directly. Details:
[`EXPERIMENT_NOTES.md`](EXPERIMENT_NOTES.md#b4-results); table: [`results/b4/comparison.md`](results/b4/comparison.md);
curves: [`results/b4/learning_curves.png`](results/b4/learning_curves.png); transitions:
[`results/b4/transitions.md`](results/b4/transitions.md).

**B3 (2026-12-06):** practice starts in round 1 beat B2, and are adopted into Track B's recipe.
- All six tasks: 60.0% against 40.1% for B2 and 18.4% for Marcos's reward, on 300 fresh test episodes (seeds 42,000–42,299).
- Against B2: +19.9 points [+4.6, +35.2], ahead on 4 of 5 seeds. Tasks completed 4.7 against 3.9 per episode.
- Every seed now drops back for BACK after FRONT and PASS tasks; BACK per attempt 89% against 55%.
- Crashes fell from 51% to 35% of episodes (4 of 5 seeds), but not significantly. Most remaining crashes follow
  LEFT or RIGHT: ego is beside its car and steers into it toward the next target. Crossing to the other side failed
  on all 433 test attempts in every arm (Marcos's too), though a scripted driver shows it is possible.

Next was B4 (above): practice starts where a task ends. Details:
[`EXPERIMENT_NOTES.md`](EXPERIMENT_NOTES.md); table: [`results/b3/comparison.md`](results/b3/comparison.md);
curves: [`results/b3/learning_curves.png`](results/b3/learning_curves.png); hand-overs:
`python -B track_b/checks/handover.py table --stage b3` ([`results/b3/handover.json`](results/b3/handover.json));
demo videos (B3 all six, B3's hand-over crash, Marcos's reward on the same episode): [`results/b3/demos/`](results/b3/demos/README.md), made by `python -B track_b/demo.py`.

**B2 (2026-12-05):** our reward trained success first beat Marcos's, and is adopted as Track B's reward.
- All six tasks: 36.7% against 15.8% for his and 0.3% for B1's `ours`, on 300 fresh test episodes (seeds 41,000–41,299).
- Against his: +20.9 points [+3.6, +38.3], ahead on 5 of 5 seeds. Against B1's `ours`: +36.5 [+24.2, +48.7].
- It attempts every task (10.7% timeouts against 54.4%) and crashes more (52.6% against 29.8%). Most of the extra
  crashes are BACK after another task, where ego must drop back behind its car: 2 of 5 seeds learned it, 3 did not.

Next was B3 (above): practice starts in round 1. Details:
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
