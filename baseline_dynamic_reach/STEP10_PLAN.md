# Step 10: the team-meeting list (plan written 2026-12-01, before any run)

The user's list from the team meeting, in the order it was given:

1. Add hold time (from scratch and fine-tune)
2. Fix task sampling
3. Compare train from scratch and fine-tune from pretrained
4. Try MetaDrive rewards
5. Try conditioning on progress
6. Test on static goals (about 20% static, 80% dynamic), possibly by adding another entry to the one-hot vector indicating the static waypoint

**Progress (2026-12-01):** 10a and 10b are done. Results are in EXPERIMENT_NOTES.md (Steps 10a and 10b) and `results/step10/`.
- The sampler fix leaves the adopted recipe level: 89.7% against 89.5%. So the baseline is not retrained.
- A 1.0 s hold drops the recipe to 18.3%. Only 0.5% of episodes are held on arrival; the rest are second entries after an overshoot.
- 10c is ready to launch as written, with hold 1.0 s and no grace.
- The evaluation scripts are `sampling_check.py` and `rescore.py` (in place of `holdcheck.py`). Two claims in section 2 were corrected; see the note there.

**10c launched (2026-12-02).**
- Arms: `E1_n256_h10` -> `O2_c1w0t4_n256_h10` -> `O3_c1w0t4_n256_h10` (scratch), and `F3_c1w0t4_n256_h10` (fine-tune, one round of 2M from `O3_c1w0t4_n256`). 8 seeds each.
- Test, pre-registered in EXPERIMENT_NOTES.md (Step 10c): `holdtest.py` on fresh seeds 80,000–80,499; then the chain re-run on chain seeds 81,000–81,499.
- One correction to section 4: the comparison is checked on the final round, not with `check_pipeline`; see the note there.

**10c done (2026-12-02; EXPERIMENT_NOTES.md, Step 10c results).**
- **Hold is learned:** fine-tune 89.3%, scratch 85.5%, zero-shot 22.0%.
- **Fine-tune against scratch:** inconclusive (+3.8 pts, p 0.41, ahead on 6 of 8 seeds).
- **Chain bar not met:** drops of 0.48 / 0.40 / 0.67 against a bar of 0.20.
- **Why:** later goals crash right after the switch, often into the car just held, from start states no training episode begins in.
- **Section 4 said** that if holding did not reduce the drop, item 5 would become the main line. The crash replay points first to training on chained goals, which needs no new input. That is proposed for the user's approval; nothing is trained.

**10a redone as feasibility (2026-12-03; EXPERIMENT_NOTES.md, "Step 10a, redone").**
- **The user's clarification:** item 2 means every sampled task must be one ego can do.
- **The check** (`feasibility.py`) drives the scripted driver, ~60 plans and then a search on copies of the episode.
- **Result:** all 500 test goals and 97% of chained goals are feasible, including FRONT then RIGHT of the same car and crossing the car.
- **The chain drop is unchanged** on feasible goals only (0.45 / 0.39 / 0.65), so the failure is the policy's, not the sampler's.

Nothing beyond 10a/10b/10c is built yet, and nothing more will be in this folder: on 2026-12-03 the shared baseline moved to `task_wrapper/` ([`../SHARED_BASELINE.md`](../SHARED_BASELINE.md)). Items 10d (MetaDrive rewards) and 10f (progress conditioning) continue there as Track B. The rest of this document is the plan only: what each item changes, why, what it costs, what it breaks, and what is still open. Bars and predictions are written here, before any run, as in Steps 8 and 9.

## 0. Where this starts

**Who did what, for the record.** The reach study's recent work (Steps 7h–9) is the user's: the Step 8 recipe **grid search** (363 runs over order x reward x width x round) and the Step 9 **multi-task evaluation** (12,000 chained-goal evaluations). It is not training work. The **multi-stage training** line — a staged curriculum with each stage warm-started from the previous one — is mostly Marcos's, and now lives in `task_wrapper/` on `main`: `SequentialTaskWrapper`, the strict BACK -> LEFT/RIGHT -> PASS LEFT/RIGHT -> FRONT task, and the three runs of 2026-11-22/30.

**What Step 9 found.** The adopted recipe `O3_c1w0t4_n256` (8 seeds, 6M) does not chain: later goals score about 0.41–0.50 below the first, in all three conditions and on every seed. The cause is the reach definition. The policy counts a slot by *passing through it* at top speed: 99.8% of its successes arrive at about 25 m/s, roughly 11 m/s faster than the anchor. So each next goal starts in a rear-end course, and 63% of later-goal crashes come within 3 s of a switch.

**The reversal this list contains.** On 2026-11-23 holding was *dropped* as a next step, on the reasoning that chained goals are a stepping stone toward a DFA-conditioned policy, so restricting the intermediate task to score better on chains does not serve that goal. Item 1 reverses that, and the reversal is justified by Step 9's diagnosis rather than in spite of it: the objection was that holding *restricts* the atomic task, but Step 9 showed that the *unrestricted* definition is what fails to compose. A "reach" that is satisfied by a 25 m/s fly-through is not an atom a DFA can sequence, because its end state is not a state the next goal can start from. Holding is therefore not a scoring trick; it is what makes the atom composable, which is precisely what a DFA-conditioned policy needs.

## 1. Order and dependencies

Item 2 must come first. It changes the task distribution, so running it after the hold experiments would make those two factors inseparable, and running it later would require redoing them. Items 1 and 3 are one experiment, not two. Items 4, 5 and 6 are independent of each other and all build on the post-item-2 baseline.

```
10a  Fix task sampling (item 2)            <- prerequisite, and re-baselines the adopted recipe
 |
10b  Hold: zero-shot re-evaluation          <- no training, sizes the gap, ~1 h
 |
10c  Hold: scratch vs fine-tune (items 1+3) <- the main experiment
 |
 +-- 10d  MetaDrive reward (item 4)         <- one IV off 10c's recipe
 +-- 10e  Static/dynamic mixture (item 6)   <- changes the observation
 +-- 10f  Progress conditioning (item 5)    <- design study first; the DFA question
```

Only 10b is cheap. Each of 10c/10d/10e is a full 8-seed pipeline, which on the Windows PC is about **3.4 h per seed** at 256 wide for a 6M O-pipeline (measured from the saved sidecars: 651 steps/s for the practice rounds, 318 steps/s for the full-task round), so **about 27 h per pipeline run sequentially**, before evaluation.

## 2. Step 10a: fix task sampling (item 2)

### What is wrong

Two defects, both already documented in EXPERIMENT_NOTES.md section 3, neither yet fixed.

**(i) The slot marginal is not uniform, and the slot is coupled to the anchor's lane.** `baseline_dynamic_waypoint/environment.py:107–110` draws the anchor first, then a slot uniformly from the slots that are legal *for that anchor's lane*:

```python
valid = [slot for slot in SLOTS
         if (slot != "left" or lane_id > 0) and (slot != "right" or lane_id < lanes_count - 1)]
slot = options.get("slot", valid[rng.integers(len(valid))])
```

On the study's 3 lanes this gives P(FRONT) = P(BACK) = (1/3 + 1/4 + 1/3)/3 = 0.306 and P(LEFT) = P(RIGHT) = (0 + 1/4 + 1/3)/3 = 0.194. The saved evaluation episodes match: over the 600 episodes of B0's three seeds, FRONT 31.0%, BACK 30.5%, LEFT 20.0%, RIGHT 18.5% (section 3 reports 62/61/40/37 of 200). So LEFT and RIGHT are drawn about **1.6x less often** than FRONT and BACK.

The coupling matters more than the imbalance. A LEFT goal never occurs with an anchor in lane 0, and a RIGHT goal never with an anchor in lane 2, so the policy never sees those combinations and the two factors cannot be separated in any per-slot result.

> **Correction (2026-12-01, after 10a's check):** the coupling is not a defect. Those two pairs are off the road under any sampler. Over 2,000 seeds, all 10 legal (slot, anchor lane) pairs occur under anchor_first. The imbalance is the only defect. Also, defect (ii) below is about 34% of episodes, not 25%: the 25% came from one 200-episode sample.

**(ii) A quarter of episodes are the same easy scenario.** Section 3: the inherited lead car is the anchor in 51 of 200 episodes (25%); it is always 12 m/s and always starts 35 m ahead in ego's lane. These episodes are much easier — random actions succeed in 15 of 51, against 8 of the other 149. The notes keep it deliberately, as part of the inherited task, and say removing it would be its own IV.

### The fix

Draw the task first, then a scenario that admits it — which is what Marcos's `PassingSequenceEnv` already does on `main` ("uniform left/right, then uniform legal anchor lane"), so this aligns the two codebases rather than diverging from them.

- **Slot first:** sample the slot uniformly from the four, then sample uniformly among the anchors whose lane makes that slot legal. If no eligible anchor exists in `distance_range`, resample the episode (bounded, as `MAX_SCENARIO_RESETS` already does for `require_blocked`).
- Add it as an `environment` setting, `goal_sampling: "slot_first"`, defaulting to `"anchor_first"` (today's behaviour). Default-off means every existing arm, checkpoint contract and saved evaluation is untouched, and `test_replay.py` keeps passing.
- **Defect (ii) is a separate switch**, not part of the same change: `scenario.randomize_lead` would give the inherited lead car a sampled speed and gap like other traffic. **Recommendation: do this as its own IV, after 10a, not bundled into it.** It is a larger change to the task than the slot marginal, and bundling the two would make the re-baseline uninterpretable.

### What it costs

This changes the task, so it breaks comparability with everything from B0 to Step 9. Concretely:

- Every success rate in Steps 1–9 is on the old distribution and is **not** comparable to any number measured after the fix.
- The adopted recipe must be **re-evaluated** on the new distribution to give 10c a baseline (no training: 8 seeds x 500 episodes, minutes).
- Whether the adopted recipe must be **retrained** on the new distribution is a real question. It was selected under the old sampling, and LEFT/RIGHT were 1.6x rarer in its training. **Recommendation: re-evaluate first.** If the re-evaluation shows the per-slot pattern is stable, keep the existing checkpoints as the fine-tune source for 10c and note the mismatch; if LEFT/RIGHT fall sharply, retraining the baseline is unavoidable and costs one pipeline (~27 h).

### Measurement

A sampling check, not a policy result: 2,000 episodes drawn from the new sampler, reporting the slot marginal (expect 25% each within sampling error), the slot x anchor-lane table (expect all 10 legal combinations occupied), the resample rate, and the per-slot initial-distance and lane-changes-needed distributions against section 3's table. Tests: that `"anchor_first"` reproduces a seeded episode exactly, and that `"slot_first"` gives a uniform marginal.

## 3. Step 10b: what a hold requirement costs with no training (evaluation only, ~1 h)

Before training anything, measure the gap. **The existing logs cannot do this.** `hold_seconds` is 0.1 and `policy_frequency` is 10, so `hold_required = max(1, round(0.1 * 10)) = 1`: one decision inside the box ends the episode. The logged `max_hold_seconds` is therefore censored at the requirement — it is exactly 0.10 s on **all 3,580 successes** of the adopted recipe's 4,000 held-out episodes (8 seeds x 500). It says nothing about how long the policy *could* hold.

So: re-evaluate the adopted recipe's 8 checkpoints with `hold_seconds` raised and no training, on the same 500 fresh episodes, at 0.1 (control, must reproduce 89.5%), 0.5, 1.0 and 2.0 s. Report success per slot, and for failures whether ego left the box longitudinally, laterally, or crashed while holding. Also report `hold_grace_seconds` 0 against 0.3 at the 1.0 s level, since a brief exit grace already exists in the inherited code and may matter more than the hold length itself.

**Prediction: success collapses to near zero at 0.5 s and is zero at 1.0 s**, because arriving 11 m/s faster than the anchor means ego clears a 3 m radius box in roughly 0.3 s. This is the measurement that turns Step 9's diagnosis into a number, and it is nearly free. If success does *not* collapse, the fly-through account is wrong and 10c should not be launched as planned.

## 4. Step 10c: hold time, from scratch and fine-tuned (items 1 and 3)

### The change

One setting: `goal_config.hold_seconds`, 0.1 -> the chosen value. **Recommendation: 1.0 s** (10 consecutive decisions). 0.5 s is too close to the 0.3 s fly-through time to clearly forbid it; 2.0 s begins to test lane-keeping endurance rather than arrival. The scripted driver reached 76% at both 1 s and 5 s holds (the 2026-11-08 note), so 1.0 s is known to be achievable.

**This needs no observation change.** `hold_progress = min(1, hold_steps / hold_required)` is already an input (`environment.py:224`), and at `hold_required = 1` it is a dead constant — zero at every step before the one that ends the episode. Raising `hold_seconds` makes an existing input informative without changing the observation layout. So the adopted checkpoint can be fine-tuned **directly, with no weight surgery** — unlike item 6, which adds an input and needs the zero-init remapping Marcos used for 69 -> 73 -> 76.

### Items 1 and 3 are the same experiment

Item 1 asks for hold "from scratch and fine-tune"; item 3 asks to compare scratch against fine-tuning from pretrained. That comparison *is* the two arms of item 1, so run it once:

- **10c-scratch:** the adopted recipe's pipeline (order O, reward c1w0t4, 256 wide, 6M), with `hold_seconds` 1.0 throughout, from random weights.
- **10c-finetune:** the adopted checkpoint, training further on the hold task. One IV against 10c-scratch: `init_policy`.

Both on all 8 seeds, both on the post-10a sampling.

**What is already known, and should not be re-derived.** The chain has run this comparison twice. B1 from scratch collapsed to never driving toward the goal (100% timeouts from ~40k transitions) while B2, the same reward from B0's policy, worked — the "success first, crash cost afterwards" pattern. P1 (from B0's policy) against P1s (fresh) made the same comparison on the passing task. The open question is therefore **not** whether fine-tuning helps in general, but whether it helps *here*, where the pretrained policy's habit is exactly the behaviour the new task forbids. That is the interesting case, and it cuts the other way from B1/B2: the adopted policy arrives fast at every slot, and the hold task penalises precisely that. Fine-tuning may be *worse* than scratch for the first time in this study.

**Bar (written before the runs).** Against 10c-scratch, on 500 fresh episodes x 8 seeds, paired by seed:
- Fine-tuning **wins**: +0.10 success or better, p < 0.05, ahead on at least 6 of 8 seeds.
- Fine-tuning **loses**: -0.10 or worse on the same terms.
- Otherwise inconclusive. The study's existing `ivcheck.check_pipeline` enforces that the two differ only in `init_policy`.

> **Correction (2026-12-02, at launch):** `check_pipeline` cannot do this. It walks both chains back round by round, and here the earlier rounds differ by design (hold practice against reach training). The check is on the final round instead: `ivcheck.check` with IV `init_policy`. `train.py` ran it at launch, and it is re-run on the saved sidecars after training.

**Predictions.**
1. Both arms reach a far lower success rate than the 89.5% of the reach task. Hold is a harder task, not the same task scored differently.
2. Fine-tuning is **ahead early and level or behind by the end**: the pretrained policy starts with the approach already learned but must unlearn the arrival speed. Moderate confidence.
3. Scratch does **not** collapse the way B1 did, because the reward here keeps the success bonus (c1w0t4 is the adopted reward, not B1's), and the practice rounds of order O give a dense early success signal.
4. BACK improves most relative to the reach task's per-slot pattern, because holding behind a car is close to following it, which the inherited traffic model already does.
5. FRONT remains the worst slot and still crashes most, since holding 35 m ahead of the anchor requires matching a slower car's speed after overtaking it.

### Then re-run Step 9

The point of hold is composition, so the deliverable is not the single-goal success rate — it is the **chain drop** re-measured with `chain.py`, 3 conditions x 500 chains, on the better of the two arms. **Bar: the drop falls below 0.20**, against Step 9's 0.41 (new car), 0.50 (same car), 0.43 (origin kept). If holding does not reduce the drop, it has not bought composability and item 5's design question becomes the main line instead.

## 5. Step 10d: MetaDrive rewards (item 4)

### What MetaDrive's reward actually is

From the MetaDrive 0.4.3 docs (`MetaDriveEnv.reward_function`; the defaults below are that page's, and ScenarioEnv's different function must not be mixed in):

```
R = driving_reward * (long_now - long_last) * lateral_factor * positive_road
  + speed_reward * (speed_km_h / max_speed_km_h) * positive_road
lateral_factor = clip(1 - 2 * abs(lateral_now) / current_lane_width, 0.0, 1.0)   # if use_lateral_reward
```

Defaults: `driving_reward` 1.0, `speed_reward` 0.1, `success_reward` 10.0, `out_of_road_penalty` 5.0, `crash_vehicle_penalty` 5.0, `crash_object_penalty` 5.0, `use_lateral_reward` False. `long_now - long_last` is a per-step delta of the lane-local longitudinal coordinate on the current reference lane. The termination values **replace** the step reward rather than adding to it (the docs' code assigns `reward = +success_reward` / `-penalty` in an if/elif chain after the dense terms).

### Why this is not a small perturbation

Three differences from this study's reward, all of which matter:

1. **Scale.** Relative to its own success bonus, MetaDrive's dense term is `1.0 / 10.0 = 0.1` per metre. This study's strongest progress level, `w01`, is `0.1 / 50 = 0.002` per metre of goal. MetaDrive's dense term is therefore about **50x stronger relative to success**. Over a 25 s episode at 20 m/s it pays about 500 against a success bonus of 10: the goal is nearly irrelevant and the objective is essentially "drive forward fast".
2. **Direction.** MetaDrive rewards progress *along the lane*, not progress *toward the goal*. This study's task has a goal that can be **behind** ego — a BACK slot sits 15 m behind the anchor, and section 3 gives its median initial distance as 55 m. For BACK, MetaDrive's driving term pays for going the wrong way. It assumes "the destination is ahead", which matches FRONT alone.
3. **It is not potential-based.** The whole reach chain rests on the argument (section 6 and `environment.py`'s docstring) that `potential_progress` cannot change the optimal policy because its discounted sum over a terminated episode is a constant. MetaDrive's driving term omits the discount factor, so its sum is path-dependent and it **can** change which policy is best — the same objection the notes already record against the inherited `progress` term.

### So what to actually run

Importing MetaDrive's numbers unchanged would test a different objective, not a different shaping, and the result would be uninterpretable in this chain. Two honest options, and they answer different questions:

- **(a) Faithful port, as a reference point.** `REWARD_PROFILES["metadrive"]` with MetaDrive's defaults and its replace-not-add termination rule, run once at 8 seeds, reported as "what MetaDrive's reward does to this task" and explicitly outside the one-IV chain. Expect it to drive fast and largely ignore the goal, with BACK worst.
- **(b) The one thing MetaDrive has that this study does not: a speed term.** `reward_weights.speed` paying `w * speed / max_speed`, as a single IV off 10c's recipe. **Recommendation: (b) is the experiment and (a) is a one-off reference.** A speed term is also the most plausible interaction with hold time, since holding a slot requires *matching* a speed rather than maximising it, and a reward that pays for speed works against that.

Note that `speed_match` and `lane` weights already exist in the single-car reward profiles on `main` and are at 0.0 there; reuse those keys rather than adding new ones.

## 6. Step 10e: static goals mixed with dynamic (item 6)

### The change

The static goal already exists: `baseline_waypoint.environment.GoalHighwayEnv._generate_goal` places a goal at a sampled distance and lane, and `DynamicGoalHighwayEnv` overrides that method to anchor it on a car. So a mixture is a dispatch in `_generate_goal`: with probability `static_fraction` (0.2) call the base implementation, otherwise the dynamic one.

### The real design question: what the anchor inputs say on a static episode

The observation carries `anchor` (4 numbers), `slot` (4-way one-hot), `slot_error` (3 numbers) and `hold_progress` — all of which are defined relative to an anchor car that a static episode does not have. The user's own suggestion, a fifth one-hot entry, is the right shape, but it has to be paired with a rule for the rest:

- **Recommendation: extend the one-hot to 5 and zero the anchor-derived inputs.** `slot` becomes `[front, back, left, right, static]`, and on a static episode `anchor` and `slot_error` are zeroed while the one-hot's fifth entry is 1. Zero is already the "no information" value for these relative, normalised inputs, and the fifth entry tells the policy that the zeros are meaningful rather than a car at ego's own position.
- The alternative — keeping 4 entries and marking static by an all-zero one-hot — is cheaper but worse: all-zero is indistinguishable from a masked or missing input, and `hold_progress` would still be ambiguous.

**This changes the observation**, from 53 inputs to 54. So, unlike 10c, fine-tuning needs the input remapping Marcos used in `task_wrapper/train.py` (expand the observation, zero-initialise the new column's weights, reset the optimizer, then check that initial action probabilities and value predictions match the source checkpoint before training). That check is worth copying rather than reinventing; it is the one piece of his pipeline this study does not already have.

### Why 20/80, and what it is for

**This should be stated as a hypothesis before the run, because the item does not say what the mixture is meant to achieve.** Two readings, which want different measurements:

- **As regularisation:** a static goal is the dynamic task with the anchor's speed set to zero and no slot geometry, so 20% static may stop the policy over-fitting to "there is always a car to chase". Measured by dynamic-task success, where the bar is *not to lose* against 10c.
- **As transfer:** static goals are the older `baseline_waypoint`/`baseline_simple_waypoint` task, so the mixture tests whether one policy covers both. Measured on both tasks separately, with the static side compared against those packages' own results.

**Recommendation: state it as regularisation, report both.** Bar: dynamic success within 0.05 of 10c (paired, 8 seeds), and static success above the 20%-of-training-data floor that a policy ignoring the static episodes entirely would reach.

## 7. Step 10f: conditioning on progress, and the DFA (item 5)

The user's answer when asked which progress signal to use is the important content here, and it is a design question rather than a settled experiment:

> "Since eventually we will have to condition on the DFA, so I guess it's the similar idea, but we need to think how we can approach this goal — what if the chained task is a whole thing, and giving its vision on the current progress? But not sure if that is meaningful at all, but if we specify different stages of passing or reaching then it feels too specific to rules again."

### The tension, and why it resolves

The worry is real: hand-specifying stages re-introduces the hand-written rules that an RL policy was supposed to learn. But it dissolves on a distinction the repository already embodies, and which is worth writing down because it decides this item's design.

**`task_dfa.py` is a DFA over driving primitives.** Its states are `(mode, lateral)` for mode in cruise/accelerate/follow_car/brake, and its alphabet is `switch_lane_left`, `accelerate`, `brake`, `follow_car`, `cruise`. That automaton encodes *how to drive*. Conditioning a learned policy on it would indeed be "too specific to rules" — it would be telling the policy the manoeuvre to execute, leaving it only the pedals.

**A DFA over task structure is a different object.** "Be behind car 1, then beside it, then ahead of it" states *what must hold and in what order*. It says nothing about lanes, speeds or gaps. That is a specification, and specifying the task is not cheating — it is the task.

This is the line to hold, and it is also the right criticism to make of the `task_wrapper` PASS stages on `main`: requiring a 15 m lead *in the selected adjacent lane*, and paying -50 for leaving that lane before the clearance is met, specifies a **route**, not an acceptance condition. It tells the policy which lane to overtake in. The reach study's slots do not do this — `left_or_right` is an acceptance condition on a position, and how ego gets there is unconstrained. Step 10f should keep that property.

So: **the DFA supplies the goal sequence and which goal is active; it never supplies the manoeuvre.** Under that rule, "conditioning on progress" is conditioning on automaton state, and the question becomes how much of the automaton the policy sees.

### Three levels, cheapest first

Each is a strictly larger amount of task information, and they are separable experiments:

1. **Where am I in the current goal.** A scalar, `1 - distance / initial_distance`, clipped. One new input. Tests whether the policy benefits from knowing its own progress at all, with no task structure involved. Note that `hold_progress` already is such an input, and 10c activates it — so **if 10c shows a gain, part of that gain is level-1 progress conditioning already**, and should be reported as such rather than attributed to hold alone.
2. **Where am I in the sequence.** The active goal's index in the chain, as a one-hot. This is the automaton's current state and nothing more. It is what Marcos's `task_progress` already does for his four stages, so his result is a precedent: the four-stage warm-started run reached 100% with stage inputs present, though that run confounds the stage input with everything else it changed.
3. **The whole task, plus the pointer.** The user's "chained task as a whole thing": the full remaining goal sequence as a sequence of tokens, plus which one is active. This is the DFA-conditioned policy the study is heading for, and `task_distribution.py` on `main` already has the machinery — `TOKENS` and a `TokenEmbedding` / `TaskEmbeddingExtractor` over `('done', 'back', 'left', 'right', 'pass_left', 'pass_right', 'front')`, which is not yet described in his README and looks like exactly this next step. **This is the item worth coordinating with Marcos before either side builds it.**

**Recommendation: do not launch a training run for this item yet.** Level 1 is partly answered by 10c for free; level 3 is the real target and should be designed jointly, after 10c says whether a held slot composes at all. A chained task is only worth conditioning on if its atoms compose, and that is exactly what 10b/10c settle.

**One thing to do now, cheaply:** the Step 9 chain evaluation already draws the whole goal sequence up front when `mode` is `"new car"`. Re-running it with the sequence *revealed* to a policy that cannot use it (an extra input at zero weight) is not informative, but recording the sequences and the per-goal outcomes in a form that a level-3 policy could be trained against is. That is a logging change to `chain.py`, not an experiment.

## 8. What breaks, and what each item costs

| Step | Changes the task | Changes the observation | Fine-tune possible | Cost |
|---|---|---|---|---|
| 10a sampling | **Yes** — breaks comparability with B0–Step 9 | No | n/a | Code + 2,000-episode check; re-evaluate the baseline (minutes) |
| 10b hold zero-shot | No (evaluation only) | No | n/a | ~1 h, no training |
| 10c hold | **Yes** | No | **Yes, directly** | 2 pipelines, ~27 h each + chain re-run |
| 10d MetaDrive/speed | Reward only | No | Yes | 1 pipeline (+1 if the faithful port is run) |
| 10e static mixture | **Yes** | **Yes**, 53 -> 54 | Yes, with remapping | 1 pipeline |
| 10f progress/DFA | Depends on level | **Yes** at levels 1–3 | Level 1 yes; level 3 with remapping | Design first, no run yet |

The single largest hidden cost is 10a: it invalidates the comparability of every number in Steps 1–9, and may force a retrain of the baseline that 10c fine-tunes from.

## 9. Open questions for the user

1. **Hold length.** 1.0 s recommended. Confirm, or set another value. 10b's result should inform this, so the plan is to run 10b first and then confirm.
2. **The inherited lead car (defect ii).** Leave it alone, or randomise it as its own IV after 10a? It is 25% of episodes and much easier than the rest.
3. **Retrain the baseline after 10a?** Recommendation: decide after the re-evaluation, not before.
4. **MetaDrive: faithful port, speed term, or both?** Recommendation: speed term as the experiment, faithful port once as a reference.
5. **The static mixture's purpose** — regularisation or transfer? It changes what is measured and what the bar is.
6. **Item 5 is a joint design question with Marcos**, since `task_distribution.py` on `main` already contains token embeddings for exactly this. Worth settling who builds it before either side starts.

## 10. Implementation checklist

New or changed, in this package unless stated:

- `baseline_dynamic_waypoint/environment.py` — `goal_sampling` setting ("anchor_first" default, "slot_first" new). Shared code: the reach, simple-waypoint and single-car packages all import it, so default-off matters.
- `environment.py` — the static/dynamic dispatch and the 5-entry slot one-hot (10e); the progress input (10f level 1).
- `config.py` — `hold_seconds` as an IV; the `metadrive` and speed-term reward profiles; the Step 10 arm table, generated as `_step8_arms` does rather than written out.
- `train.py` — observation remapping with the initial action/value equivalence check, ported from `task_wrapper/train.py` (10e, 10f).
- `chain.py` — log the full goal sequence per chain (10f).
- New: `holdcheck.py` (10b), `sampling_check.py` (10a).
- Tests: `test_environment.py` for both samplers and the static mixture; `test_replay.py` must still reproduce `O3_c1w0t4_n256_seed16` exactly after every change above.
- `ivcheck.py` — `hold_seconds`, `goal_sampling` and `static_fraction` as recognised IVs; `check_pipeline` factors for the scratch/fine-tune comparison.

## 11. Suggested first move

10a and 10b together: one is a prerequisite for everything and the other is an hour of evaluation that could invalidate the plan's main premise. Neither needs a training run, and between them they decide whether 10c is launched as written.
