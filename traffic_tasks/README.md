# Random tasks among other cars

One random task after another, without a reset, among 3 to 8 cars. The start and the target car are sampled.
**An episode ends only with a crash or when a task runs out of time.**
Built on `task_wrapper/`, which is unchanged: same tasks, success rules, five actions and 88 inputs.

**Status (2026-12-08):** one model trained from random weights for 10M decisions (`results/mdppo_seed7/final.zip`).
It finishes 94% of the tasks it starts, but most episodes still end in a crash.

## Result

Final test: 300 new scenarios (seeds 60000-60299), each stopped after 30 finished tasks. One training seed.

| | One-car model, not trained here | Trained here, top-choice actions | Trained here, sampled actions |
|---|---|---|---|
| Tasks finished per episode (mean) | 1.66 | 13.34 | 14.38 |
| Attempted tasks finished | 62.4% | 94.0% | 94.9% |
| Episodes with at least six tasks | 7.7% | 67.3% | 68.3% |
| Episodes that reach 30 tasks | 0% | 15.3% | 22.7% |
| Episodes ending in a crash | 43.3% | 52.3% | 77.0% |
| Crashes per attempted task | 16.3% | 3.7% | 5.1% |
| Episodes ending in a timeout | 56.7% | 32.3% | 0.3% |
| Broken rules per episode | 0.12 | 0.70 | 0.29 |

Top-choice: the most likely action every time. Sampled: drawn from the policy, as in training. Crashes per episode are
not comparable between columns, because better models drive for longer; crashes per attempted task are.
More cars make it harder: crashes per attempted task go from 1.9% with 3 cars to 7.2% with 8 (top-choice).

How it fails, on 200 other scenarios (seeds 12000-12199, top-choice actions, 110 crashes and 56 timeouts):

- **Timeouts are a standoff.** In 54 of 56, ego is ahead of the target in the same lane and brakes to its lowest speed
  (5 m/s) to let it by. The target follows its lane, so it slows down behind ego too, and both wait until time runs out.
  Changing lane would solve it. In that state the policy gives braking about 77% and a lane change 22%, so
  top-choice actions never leave, while sampled actions do.
- **Crashes come with lane changes.** All 110 came within 1.5 s of a lane change or an attempt at one, against 37% of all
  decisions. In 69 of 110 the other car was alongside.

Videos in `results/scenarios/`: `mdppo_seed7_10037.gif` (six tasks among 8 cars) and `mdppo_seed7_10020.gif` (a crash
after four tasks). `mdppo_seed7_60039_146_tasks.mp4` is the longest of the 300 test episodes when the 30-task stop is
removed: 146 tasks in 888 s with top-choice actions, ended by a timeout (8x real time; the 46 episodes that reached 30 are in
`results/mdppo_seed7/longest_episodes.json`). `seed10020.gif` is the one-car model under the earlier six-task rules.

## Overtaking every car

`overtake_all.py` is an evaluation only, the model was not trained for it. Ego starts 20-40 m behind all 3-8 cars and gets
one PASS after another, nearest car first, until it has overtaken every car. 300 new scenarios (seeds 61000-61299):

| | Every car overtaken | Cars overtaken | Crash | Timeout |
|---|---|---|---|---|
| Trained here, top-choice actions | 57.7% | 66.1% | 39.3% | 3.0% |
| Trained here, sampled actions | 63.0% | 66.2% | 37.0% | 0% |
| One-car model, top-choice actions | 6.0% | 19.7% | 46.3% | 47.7% |
| Scripted driver, best of up to 46 tries | 96.3% | | | |

| Cars in the episode | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| Every car overtaken (trained here, top-choice) | 90% | 82% | 56% | 51% | 38% | 24% |

- The scripted driver knows every car's position and may retry a scenario, so it shows what is possible, not a fair rival.
- A PASS of a far car starts over once its goal is within 70 m, the most used in training. Without that
  (`--no-restart`) every car is overtaken in 46.3% and timeouts rise to 14.7%: after a long chase ego stays just short of the
  15 m lead it needs.
- A car that ego gets 15 m ahead of during another car's PASS counts as overtaken too.

Video: `results/scenarios/mdppo_seed7_61010_overtake_all.gif` (8 of 8 cars).

## Scenarios written as an automaton

`scenarios.py` is an evaluation only. Each state of a small automaton (DFA) holds one task; a finished task leads to the next
state, a crash or a timeout rejects. The automaton chooses the tasks, the model only sees the current one. 200 starts per
script (seeds from 62000), share that finishes the whole script:

| Script | Top-choice | Sampled |
|---|---|---|
| BACK of A, PASS A, FRONT of A (the cut-in) | 82.5% | 86.5% |
| the same, then a fixed point | 81.5% | 85.5% |
| PASS A, FRONT of A, a fixed point, BACK of B | 81.5% | 87.0% |
| LEFT of A, RIGHT of A | 0% | 0% |
| LEFT of A, BACK of A, RIGHT of A | 71.5% | 73.5% |
| RIGHT of A, LEFT of A | 0% | 0% |
| RIGHT of A, BACK of A, LEFT of A | 78.0% | 76.0% |

The model cannot switch between the two sides of the same car: it drives into it. One more state solves most of that.

## A fixed point instead of a moving goal

`fixed_vs_moving.py` asks the same model for a cut-in in two ways, on the same 200 starts (seeds from 63000, top-choice
actions): with FRONT of car A, which moves with the car, or with a fixed point where that place will be in T seconds.

| Goal | Moving | T = 0 s | 2 s | 4 s | 6 s | 8 s | 10 s | 12 s |
|---|---|---|---|---|---|---|---|---|
| Cut-in: A's lane, 15-25 m ahead | 176 | 0 | 0 | 2 | 14 | 18 | 13 | 7 |
| Anywhere ahead of A in its lane | 176 | 0 | 3 | 10 | 28 | 55 | 66 | 109 |

So a fixed point can overtake, but it rarely cuts in. STATIC points were 60-90 m ahead in training; many of these are not.

## Traffic that reacts against replayed traffic

`reactive_vs_replay.py` runs the same model on the same 300 test starts (seeds from 60000, top-choice actions, stopped
after 10 tasks) twice: with the usual IDM traffic, and with traffic that no longer sees ego. The second is a stand-in
for a recording made without ego: the cars still follow IDM among themselves, but never brake or move over for ego.

| Traffic | Tasks per run | Runs with a crash | Of these, hit by a car from behind |
|---|---|---|---|
| Reactive (IDM) | 7.1 | 82 of 300 (27%) | 37 |
| Replayed (ignores ego) | 4.6 | 189 of 300 (63%) | 146 |

So most of the extra crashes are a car behind that never brakes: a test with replayed traffic blames the tested car for
them.

## Random start and traffic density

Short trainings of 1M decisions with the final reward, seed 7, one each (`ablations.py`, `results/ablations.json`). Tasks
finished per episode, stopped at 10, on 150 scenarios per test: top-choice / sampled actions.

| Trained with | Test: 3-8 cars | Test: the fixed start | Test: 3 cars | Test: 5 cars | Test: 8 cars |
|---|---|---|---|---|---|
| 3-8 cars, random start (the normal setup) | 4.7 / 6.5 | 6.5 / 6.2 | 4.9 / 6.8 | 4.9 / 5.1 | 3.1 / 4.0 |
| 6 cars, one fixed start | 2.9 / 2.9 | 2.5 / 3.5 |  |  |  |
| 3 cars | 3.3 / 4.4 |  | 3.0 / 4.6 | 3.1 / 4.1 | 2.4 / 3.2 |
| 5 cars | 6.3 / 7.0 |  | 6.3 / 7.7 | 5.6 / 6.8 | 5.1 / 5.3 |
| 8 cars | 5.2 / 7.1 |  | 3.5 / 6.9 | 4.3 / 6.5 | 3.7 / 5.4 |

- **Random starts are better, even on the fixed start itself.** That start has six cars, all of them behind ego, so another
  fixed start could give other numbers.
- **Denser traffic is harder to drive in, but did not slow down learning in these runs.** Tasks per episode grow about equally fast in training with 3, 5
  and 8 cars. The model trained with 3 cars is the weakest in every test, also behind the mix of 3-8 cars. Training with
  5 or 8 cars did better than that mix with sampled actions. 5 against 8 is not clear with one training each.

## Reward terms and hints

The same short trainings, each with one change, on the random-start test (150 scenarios, top-choice / sampled actions).
The personal space (scenario `{"personal_space": true}`) replaces the risk term with a gap in front of every car of
2 m + 0.5 s of the rear car's speed, penalised by how much of it is used. It changes the reward only, not the inputs.

| Trained with | Tasks per episode | Episodes with a crash | Broken rules per episode |
|---|---|---|---|
| The final reward (the normal setup) | 4.7 / 6.5 | 46% / 56% | 0.41 / 0.79 |
| No risk term | 2.0 / 5.8 | 23% / 63% | 0.77 / 0.54 |
| No rule term | 5.7 / 6.3 | 41% / 53% | 0.72 / 1.05 |
| No route and speed hints in the inputs | 3.3 / 3.6 | 25% / 38% | 0.09 / 0.47 |
| Personal space as the risk term | 5.1 / 6.0 | 43% / 69% | 0.39 / 0.59 |

- **The risk term matters most:** without it the top-choice model finishes far fewer tasks.
- **Without the rule term** the model finishes more tasks but breaks rules about twice as often.
- **Without the hints** it still learns, but more slowly.
- **Personal space ties with the risk term.** One training each, so only large differences count; the final model keeps
  the risk term.

### Three seeds for the rule term

Seeds 8 and 9 of the final reward and of the reward without the rule term (`seed8_all_terms`, `seed8_no_rule`, ...):

| Trained with | Seed 7 | Seed 8 | Seed 9 | Average | Broken rules per episode (average) |
|---|---|---|---|---|---|
| The final reward | 4.7 | 5.9 | 6.3 | 5.6 / 6.5 | 0.38 / 0.57 |
| No rule term | 5.7 | 5.7 | 5.7 | 5.7 / 6.5 | 0.81 / 1.05 |

Tasks per episode with top-choice actions, then the average as top-choice / sampled. **The rule term costs no tasks
and halves the broken rules**, in every seed. Seed 7's gap was chance: the same reward gave 4.7 to 6.3 tasks over the
three seeds, so a one-seed difference under about 1.5 tasks is not reliable.

### The six-task reward in this setup

The one-car six-task model's reward is r = 50·success − 50·crash − 10·timeout − 50·leaving the passing lane − 0.05 per
decision + 0.2·in goal + 0.1·metres gained, plus a route cost C and a tracking error E that exist only for one car and
one goal. Without C and E, divided by 50 so a task is worth 1 (`pilot_old_weights`), and with single terms put back:

| Trained with | Tasks per episode | Crash | Timeout | Broken rules per episode |
|---|---|---|---|---|
| The final reward | 4.7 / 6.5 | 46% / 56% | 31% / 0% | 0.41 / 0.79 |
| The six-task reward / 50 | 2.8 / 4.9 | 15% / 57% | 78% / 22% | 0.53 / 0.04 |
| The six-task reward, original x50 scale | 1.1 / 3.4 | 16% / 58% | 83% / 33% | 0.10 / 0.07 |
| The final reward x50 | 2.3 / 6.2 | 15% / 60% | 79% / 3% | 0.31 / 0.61 |
| Final reward, old timeout 0.2 instead of 0.5 | 3.6 / 5.6 | 17% / 56% | 71% / 14% | 0.20 / 0.44 |
| Final reward, old progress 0.002 and in goal 0.004 | 5.0 / 6.1 | 32% / 51% | 45% / 12% | 0.15 / 0.44 |
| Pilot: progress 0.02 | 5.1 / 5.6 | 33% / 60% | 39% / 7% | 1.51 / 1.06 |
| Pilot: crash 2 and risk 0.05 | 2.8 / 4.5 | 11% / 31% | 81% / 48% | 0.19 / 0.37 |

- **Scale the reward so a task is worth 1.** At x50 both rewards learn far less in 1M decisions. Their value loss stays
  at 3.9 and 6.4 (0.07 at the normal scale), close to the RLlib-style value-loss clip of 10, past which a sample gives
  the value network no gradient.
- **The stronger timeout explains most of the gap** to the six-task reward: with the old 0.2 the model waits until the
  time runs out in 71% of episodes.
- **The 5x stronger progress and in-goal terms are not needed:** the old weights did as well (5.0 tasks, fewer crashes
  and broken rules, more timeouts). One seed, inside the seed spread above.

The full write-up, with every input and reward term and why, is `docs/reward_justification.pdf`.

## What is sampled

| What | How |
|---|---|
| Traffic | 3-8 cars over 200 m, any lane, at least 25 m apart in a lane. They follow the car ahead (IDM), keep their lane, with their own preferred speed: 13-17 m/s for the whole road, then up to 2 m/s more or less per car (11-19 m/s) |
| Start | Number of cars, ego's lane, speed (10-20 m/s) and place among the cars are each drawn once with equal chance; then positions are redrawn until no car in ego's lane is too close |
| Task | 20% STATIC; otherwise one of FRONT, BACK, LEFT, RIGHT, PASS LEFT, PASS RIGHT with equal chance. The drawn task is kept |
| Target car | Equal chance among the cars that can host the task and pass the finishability check, so it can be the same car or a new one |
| Time limit | 15 s + 0.2 s per metre between ego and the goal when the task is drawn: about 19 s at 20 m, 29 s at 70 m |

A car can host a task if the goal is on the road, within 70 m of ego, at least 12 m from other cars now and when ego
can be there, not behind a wall of cars, and not already reached.

**The drawn task is kept (2026-12-11, `task_choice: exact`).** For the first task, the positions are redrawn (same
plan) until a car can host it. Later, a task that no car can host now is *owed* and offered first at the next draws.
The first version used another task instead (`task_choice: substitute`), which happened for 12-14% of relative tasks,
mostly LEFT, RIGHT and PASS and more often in dense traffic.

**Every task is checked finishable (`check_feasible: true`).** Before a task starts, the scripted driver of
`check_achievable.py` must finish it within its time limit on a copy of the world: 6 fixed styles, then
`check_searches` (4) random ones. Hosts are tried in random order. If 12 draws in a row find nothing that passes
(ego is about to crash whatever it does), the next task is placed unchecked and counted in
`info['sampler']['unchecked_tasks']`. Without the check, 0.3% of first tasks and 0.8% of later tasks could not be
finished even with 66 tries (mostly BACK and FRONT on a new car). The check slows training from 1,795 to 652 decisions
per second (5 environments). Of the finishable tasks, 2 in 2,532 needed more than the 10 tries now used.

**Ego's place among the cars is even (`ego_place: even_among_cars`).** Drawing a point along the 200 m put ego behind
or ahead of all cars 4-7% less often than between them (100,000 resets). `uniform_span` is the first version.

- **Breaking a rule does not end the episode.** Leaving the passing lane during PASS costs a penalty and the PASS starts
  over. Driving past a STATIC point costs the same, and the point is put 60-90 m ahead. The clock runs on.
- **Traffic stays around ego:** a car more than 130 m away re-enters at the other end, unless it is the target.
- **Inputs:** same 88, same layout. Crash risk covers every car, positions are measured from where the current task
  began, and the "share of the six tasks done" input is always 0.

**Audit** (`audit_sampler.py`; [new](results/sampler_audit.json), [first version](results/sampler_audit_old.json)).
No policy and no test seed is used. Shares of tasks:

| | STATIC | FRONT | BACK | LEFT | RIGHT | PASS L | PASS R |
|---|---|---|---|---|---|---|---|
| Target | 20.0% | 13.3% | 13.3% | 13.3% | 13.3% | 13.3% | 13.3% |
| First version, first task (20,000) | 20.7% | 14.8% | 15.8% | 11.9% | 12.6% | 11.9% | 12.3% |
| First version, later tasks | 19.6% | 15.4% | 15.2% | 12.6% | 12.2% | 12.8% | 12.3% |
| Now, first task (10,000) | 19.7% | 13.2% | 13.2% | 13.4% | 13.0% | 14.1% | 13.5% |
| Now, later tasks (3,660) | 20.2% | 13.2% | 13.8% | 12.5% | 13.0% | 13.9% | 13.4% |

- Now every share is inside its 95% interval except first-task PASS LEFT (14.1%, chance: the first task is never
  replaced). Later LEFT is 0.8 points low: 1.6% of draws are still owed when an episode ends, mostly LEFT and RIGHT.
- Ego's place among the cars: even for 3-8 cars (one p of 0.002 at 5 cars among six tests; the place is drawn
  before any check and matched the plan in 1,500 of 1,500 resets).
- A second check with new random searches finished 915 of 915 later tasks that the sampler had accepted.

## Reward

```
r = 1 done - 1 crash - 0.5 timeout - 0.3 violation - 0.001 + 0.02 in_goal + 0.01 (d_prev - d) - 0.02 risk
```

`d` is the straight-line distance to the goal in metres. `risk` (0 to 1) is a short time to collision with any car ahead,
or changing into a lane with a car alongside. Compared with the six-task run:

- The route cost C, with its preferred speed and FRONT's passing-lane route, is gone. So is E, except the crash risk.
- Everything is scaled so that a finished task is worth 1, because the MDPPO value loss is clipped at 10.

The weights were chosen with four pilots of 1M decisions (one seed each; 150 scenarios, seeds 11000-11149, stopped at
10 tasks). Tasks per episode, with top-choice and sampled actions:

| Pilot | Top-choice | Sampled | Crash / timeout (top-choice) | Broken rules per episode (top-choice) |
|---|---|---|---|---|
| **Weights above (used)** | 4.65 | 6.20 | 46% / 31% | 0.41 |
| Progress 0.02 | 5.14 | 5.63 | 33% / 39% | 1.51 |
| Old weights without C and E | 2.84 | 4.85 | 15% / 78% | 0.53 |
| Crash 2, risk 0.05 | 2.77 | 4.47 | 11% / 81% | 0.19 |

The first two are too close to separate with one seed each; the first breaks fewer rules.

## Training

PPO settings of crosscheck's `mdppo` (RLlib's PPO loss and defaults), random weights, seed 7, 5 environments, 10M
decisions, about 2 h 40 min on a laptop CPU. A checkpoint and a 50-episode check every 500k decisions.

## Commands

From the repository root, with `PYTHONPATH=.` and `task_wrapper/.venv`:

```
python -B -m unittest traffic_tasks.test_environment
python -B -m traffic_tasks.check_achievable --episodes 500
python -B -m traffic_tasks.audit_sampler
python -B -m traffic_tasks.train --run-name mdppo_seed7
python -B -m traffic_tasks.evaluate traffic_tasks/results/mdppo_seed7/final.zip --episodes 300 --seed 60000 --output traffic_tasks/results/mdppo_seed7/test.json
python -B -m traffic_tasks.overtake_all traffic_tasks/results/mdppo_seed7/final.zip --output traffic_tasks/results/mdppo_seed7/overtake_all.json
python -B -m traffic_tasks.render traffic_tasks/results/mdppo_seed7/final.zip --seed 10037 --name mdppo_seed7_10037
python -B -m traffic_tasks.render traffic_tasks/results/mdppo_seed7/final.zip --overtake-all --seed 61010 --name mdppo_seed7_61010_overtake_all
python -B -m traffic_tasks.scenarios traffic_tasks/results/mdppo_seed7/final.zip --output traffic_tasks/results/mdppo_seed7/scenarios.json
python -B -m traffic_tasks.fixed_vs_moving traffic_tasks/results/mdppo_seed7/final.zip --output traffic_tasks/results/mdppo_seed7/fixed_vs_moving.json
python -B -m traffic_tasks.reactive_vs_replay traffic_tasks/results/mdppo_seed7/final.zip --output traffic_tasks/results/mdppo_seed7/reactive_vs_replay.json
python -B -m traffic_tasks.ablations --workers 6
```

The reward checks were trained like this (1M decisions, `--eval-every 200000`), then tested by `ablations`:

```
python -B -m traffic_tasks.train --run-name seed8_no_rule --seed 8 --timesteps 1000000 --reward '{"violation":0}'
python -B -m traffic_tasks.train --run-name term_timeout_old --timesteps 1000000 --reward '{"timeout":0.2}'
python -B -m traffic_tasks.train --run-name term_shaping_old --timesteps 1000000 --reward '{"in_goal":0.004,"progress":0.002}'
python -B -m traffic_tasks.train --run-name scale_old_x50 --timesteps 1000000 --reward '{"done":50,"crash":50,"timeout":10,"violation":50,"time":0.05,"in_goal":0.2,"progress":0.1,"risk":0}'
python -B -m traffic_tasks.train --run-name scale_new_x50 --timesteps 1000000 --reward '{"done":50,"crash":50,"timeout":25,"violation":15,"time":0.05,"in_goal":1.0,"progress":0.5,"risk":1.0}'
```

`slide_media.py` makes the clips of the presentation (`results/scenarios/slides_*.gif`); its docstring lists the seeds.

`--resume` continues a stopped training; `--sampled` tests with sampled actions. Seeds 10000-10099 are for monitoring.
Seeds 60000-60299 and 61000-61299 have now been used once: compare later models on them, but do not tune on them.
