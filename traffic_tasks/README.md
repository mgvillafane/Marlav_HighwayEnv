# Random task sequences among other cars

Six random tasks in a row, without a reset, among 3 to 8 cars. The start and the target car are sampled.
Built on `task_wrapper/`, which is unchanged: same tasks, success rules, five actions and 88 inputs.

**Status (2026-12-07):** environment, training and evaluation code work. No full training has been run.

## What is sampled

| What | How |
|---|---|
| Traffic | 3-8 cars over 200 m, any lane, at least 25 m apart in a lane. They follow the car ahead (IDM), keep their lane, with their own preferred speed: 13-17 m/s for the whole road, then up to 2 m/s more or less per car (11-19 m/s) |
| Start | Any lane, anywhere in that 200 m, 10-20 m/s; starts too close to a car in the same lane are redrawn |
| Task | 20% STATIC; otherwise one of FRONT, BACK, LEFT, RIGHT, PASS LEFT, PASS RIGHT with equal chance |
| Target car | After the task: equal chance among the cars that can host it, so it can be the same car or a new one |
| Time limit | 15 s + 0.2 s per metre between ego and the goal when the task is drawn: about 19 s at 20 m, 29 s at 70 m |

A car can host a task if the goal is on the road, within 70 m of ego, at least 12 m from other cars, and not already
reached. If no car can host the drawn task, another task is used (recorded as `wanted_slot`).

Two inputs are computed differently from the one-car setup: crash risk covers every car, and positions are measured
from where the current task began. The scenario and reward numbers are in `settings.json`.

## Training plan

1. **Round 1, success first (2M decisions):** +1 per finished task, nothing else. A crash still ends the episode.
2. **Round 2, crash cost (2M decisions):** continue from round 1 with +1 per task, -1 per crash or PASS lane
   violation, -0.004 per decision.

Both rounds use the same traffic, so only the reward and learning rate change. Start from random weights, with training
seeds 7, 107, 207, 307 and 407. The rewards, order and PPO settings are Track B's B3 recipe (60.0% all-six with one car).
B3's practice starts are replaced by the sampled start. Whether the recipe carries over to traffic is what this
experiment tests.

If round 1 does not learn, lower `cars` to `[1, 3]` first. Compare one change at a time.

## Commands

From the repository root, with `PYTHONPATH=.` and `task_wrapper/.venv`:

```
python -B -m unittest traffic_tasks.test_environment
python -B -m traffic_tasks.train --seed 7 --run-name base_seed7
python -B -m traffic_tasks.evaluate traffic_tasks/results/base_seed7/crash_cost/final.zip --episodes 300 --seed 60000 --output traffic_tasks/results/base_seed7/test.json
python -B -m traffic_tasks.render task_wrapper/models/ppo_mixed_static20_dynamic80_continue_seed7_3m.zip --seed 10020 --label "One-car model"
```

Seeds 10000-10099 are for monitoring. Keep 60000-60299 for one final test. Report all-six success, tasks finished,
crashes, and the splits by task, number of cars, and same or new target car.

## Starting point to beat

The current one-car model, not trained on this traffic, on monitoring seeds 10000-10099
(`results/one_car_model_untrained_on_traffic.json`): 8% of episodes finish all six, 1.48 tasks on average,
42% crash, 44% time out, 6% break the PASS lane rule. 40% of episodes finish no task.

## Not done yet

- A scripted driver, to check how many sampled tasks are possible within their time limit. The 216 one-car
  scripted solutions in `task_wrapper` fit the new limits, but that check has no other traffic. Do this before long training.
- In the 100 episodes above, 46 of 95 later car tasks kept the same target car, and 9% of tasks were replaced.
  Check whether this comes from traffic spreading out, and adjust `span`, `speed_spread` or `target_max_distance`
  if needed.
