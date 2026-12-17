# Round 3: longer training, curriculum, hints (pre-registered 2026-12-15, before any training)

Same as the earlier rounds: MDPPO (crosscheck `mdppo`, no changes), multi-car `traffic_tasks` (3-8 cars), seeds
1007-1407 paired across arms, deterministic test on 300 episodes (seeds 151000-151299, stopped at 10 tasks) and the
8-car test (152000-152299). Every comparison changes one thing.

| Comparison | Arm | Control | The one change |
|---|---|---|---|
| reward_at_10m | `pl_henry_seed<s>` | `pl_marcos_seed<s>` | Henry's reward instead of Marcos's, both trained to 10M |
| curriculum | `pl_henry_cur_seed<s>` | `pl_henry_seed<s>` | success-only reward (+1 per task, nothing else) for the first 5M decisions, then Henry's reward with a fresh optimizer state (Track B's success-first stage, `crosscheck/train.py`, at the same half-way point) |
| hints_at_10m | `ph_no_hints_seed<s>` (10M) | `pl_marcos_seed<s>` (10M) | the 6 hand-made hint inputs set to zero, in training and in every test (`{"hide_hints": true}`) |
| hints_at_4m | `ph_no_hints_seed<s>` at its 4M checkpoint | `pc_mdppo_seed<s>` (4M, tested in reward_multicar/) | the same |

How the 10M runs are made:
- `pl_marcos` and `pl_henry` continue the reward test's 4M runs (`pc_mdppo`, `pr_henry`) from their 4M checkpoint,
  copied so the originals stay. Resuming restores the networks, the optimizer state and the adaptive KL coefficient
  (checked: 0.3 at 4M in `pc_mdppo_seed1007`); new episodes are seeded `seed + 1000`.
- The curriculum and no-hints runs train 0-4M, stop, and resume to 10M the same way, so all 10M arms share the same
  break.
- `traffic_tasks/train.py` refuses a resume whose settings differ from run.json.

The 6 hints (navigation inputs 7-12), every input computed by the hand-made driving plan: `navigation_lateral_error`
(the staged route's lateral target; on FRONT the passing lane, then a blend back), `preferred_minus_ego_speed`,
`preferred_speed`, `front_merge_fraction`, `front_pass_fraction`, `front_merge_clearance` (how far past the hand-set
pass margin, i.e. when to cut in). Main's `hide_guidance` covers the first five only; `hide_hints` adds the sixth.
Checked: hiding them changes only these inputs, which become 0. Not counted as hints (kept): world facts (cars, target
car, lanes free), the task (slot, token, task category, `passing_route` = which side a PASS task asks for), geometry
to the goal (goal delta, slot error, lane differences), and crash risk (a time-to-collision summary of what the car
inputs show; also what the reward's risk term uses).
Changed after launch (2026-12-15, at under 0.5M decisions, before any result): the first launch hid 5 hints and
stopped the no-hints arm at 4M; it was stopped, deleted and relaunched with 6 hints and 10M at Henry's request.

Code checked before launch: the simulator speed-up (skipping observations in the feasibility-check copies, caching the
observation space) gives byte-identical observations, rewards and task draws on 40 episodes; a 60k smoke run of the
reward switch switched at the right step and resumed past it correctly.

**Decision rules** (as in the confirmation round), on tasks per episode, main test, paired by seed:
- reward_at_10m: a tie if the mean difference is under 0.5 tasks; otherwise the better reward is better at 10M.
- curriculum: helps if the mean gain is at least 0.5 and positive on at least 4 of 5 seeds; hurts the same way
  reversed; otherwise no clear effect.
- hints (at 4M and at 10M separately): needed if removing them drops at least 1.0 on all 5 seeds; not needed if the
  mean drop is under 0.5; otherwise small.

**Predictions:**
1. reward_at_10m: the gap shrinks from -0.33 at 4M (Henry's curve was still rising faster) and is a tie.
2. curriculum: no clear effect at 10M. Without it no seed failed to explore on the multi-car task, which is what the
   curriculum was for; the 5M without crash or time costs may even cost some safety.
3. hints: at 4M, small or needed (Marcos's single 1M run lost 1.4 tasks without 5 of them). At 10M the gap is smaller
   than at 4M (without hints learning is slower, not capped); Henry's guess is that it may even close or reverse.

## Results (2026-12-16)

All 20 runs reached their target (10M; the no-hints arm also tested at its 4M checkpoint). Checked after the run:
- every curriculum run logged the switch at exactly 5,000,000 with a fresh optimizer;
- the no-hints runs have `hide_hints` in run.json and were tested with it on (the test merges the arm's scenario);
- the resumed runs were launched with the arm's reward and passed the resume settings check.

One harmless difference: the continued runs (`pl_marcos`, `pl_henry`) got an empty log folder from the no-op "train to
4M" step, so after 4M their simulators were reseeded with offset 2000 instead of 1000. That only changes the random
stream, not any setting.

Full tables: `table.md`. Curves (check episodes during training, not the test): `training_curves.png`.

Main test, tasks per episode, paired by seed (95% range over seeds in brackets):

| Comparison | Difference | Per seed | Rule says |
|---|---|---|---|
| Henry vs Marcos reward, 10M | -0.27 [-0.68, -0.15] | all 5 negative | tie (under 0.5) |
| Curriculum vs none (Henry reward), 10M | +0.16 [-0.12, +0.46] | 4 of 5 positive | no clear effect |
| No hints vs hints, 4M | -0.39 [-1.02, +0.49] | 3 of 5 negative | not needed (under 0.5) |
| No hints vs hints, 10M | -0.43 [-0.88, -0.20] | all 5 negative | not needed (under 0.5) |

The dense (8-car) test agrees on every comparison: -0.31, -0.13, -0.19, -0.43.

What else the numbers show:
- Longer training helped every arm a little: Marcos's reward 6.27 -> 6.84 on the test from 4M to 10M. The check-episode
  curves rise slowly to about 7 by 10M and flatten over the last 1-2M. More training alone will not reach 10 tasks.
- The arms that lose all lose the same way: twice the timeouts (Marcos reward 11.5%; Henry reward 24.0%; no hints
  24.6%) with equal or fewer crashes (4.9%; 3.9%; 4.2%). Henry's reward has no timeout or progress term, and the hints
  carry the suggested speed, so both losses look like the car driving too cautiously, not unsafely.
- The curriculum halved Henry's timeouts (24.0% -> 12.7%) but raised crashes (3.9% -> 5.2%), so its net effect on tasks
  is close to zero.

Predictions:
1. Reward tie at 10M: held by the rule, but the gap barely shrank (-0.33 -> -0.27) and is negative on every seed, so
   Marcos's reward is slightly but consistently better here.
2. Curriculum, no clear effect: held.
3. Hints: wrong in both parts. At 4M the drop (-0.39) is below the "small" range, and at 10M the gap did not shrink
   (-0.43). Without hints the model learns about as fast (its curve matches Marcos's from 2.5M on) but ends slightly
   lower; the 6 hints are worth roughly 0.4 tasks per episode, mostly through fewer timeouts.

## Post-hoc: safety metrics and timeout demos (2026-12-16, not pre-registered)

Asked after seeing the results: is Henry's reward safer, and what do its timeouts look like? `safety_metrics.py`
writes `safety_metrics.md` from the saved tests; nothing was retrained. Because these metrics were chosen after the
results, they describe the trade-off; they do not overturn the pre-registered verdicts above.

At 10M on the main test, Henry's reward vs Marcos's:
- crash per attempted task 3.9% vs 4.9% (about 20% fewer), lower on 5 of 5 seeds; finished tasks per crash 23.6 vs
  19.2, and crashes per minute driven 0.37 vs 0.49, both better on 5 of 5. The dense test and 4M agree (4/5 or 3/5).
- timeout per attempted task 3.4% vs 1.6%, worse on 5 of 5.
- success minus crash per attempted task (the earlier score): 0.887 vs 0.886, a tie (3 of 5 seeds).
So Henry's reward trades a few more timeouts for fewer crashes, at the same score.

Henry's timeouts happen mostly on lane-relative tasks: LEFT 7.4%, RIGHT 6.0%, BACK 8.0% of attempts (Marcos 1.4%,
1.5%, 5.4%). Of the 206 Henry timeouts where Marcos's model got the identical task (same episode, index and car),
Marcos's model finished 107, crashed on 53 and also timed out on 46.

Demos (`demos/`, the same test episodes, rendered with `traffic_tasks.render`; outcomes match the saved tests):
- A, seed 1007 episode 151016, LEFT of car 1: Henry's model drives level with the goal box in the next lane for the
  full 16.7 s and never changes lane, though the lane is free; Marcos's finishes in 3.1 s.
- B, seed 1407 episode 151080, LEFT of car 3 (two lanes over, car 5 near the goal): Henry's again holds level without
  moving over and times out; Marcos's crashes at 2.8 s.
- C, seed 1407 episode 151025, BACK of car 3 (two lanes over): Henry's holds level with the goal in its own lane for
  20.9 s; Marcos's finishes in 6.0 s.
In all three the car matches the goal's position along the road but does not make the lateral move: a freeze before
lane changes, which is where crashes happen and where Henry's reward has no signal except the final +1.
