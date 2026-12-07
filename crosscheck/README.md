# Cross-check: the MetaDrive setups in HighwayEnv

**Question:** do the rewards, observations and PPO settings tested in MetaDrive rank the same way in HighwayEnv?

Hanjook rebuilt our single-car, one-goal task in MetaDrive and trained five setups there
([marlav_metadrive](https://github.com/hanjook/marlav_metadrive)). This folder trains the same setups in HighwayEnv,
plus two versions of Henry's reward, and puts both simulators in one table:
[`results/comparison.md`](results/comparison.md).

The models are **retrained** here, not transferred: MetaDrive policies output steering and throttle, HighwayEnv
policies choose one of five actions.

## The seven models

Every model is one change away from `base`. Task: one car at a constant 12-18 m/s, one goal per episode (FRONT, BACK,
LEFT or RIGHT), 30 s, 1.5M decisions, training seed 7.

| Model | Change from base | HighwayEnv test (seed 7) |
|---|---|---|
| `base` | none | 93/100 (existing run `ppo_maneuver69_notrack_side10_seed7_1p5m`) |
| `mdreward` | MetaDrive reward H | 1/100; 72 with sampled actions |
| `mdppo` | RLlib's default PPO settings | 100/100 |
| `henry_scratch` | +1 success, -1 crash, -0.004 per decision, nothing else | 5/100 |
| `henry_success_first` | same, but +1 success only for the first 750k decisions; then a fresh optimizer | 76/100; 89 with sampled actions |
| `nonav` | the 16 navigation inputs set to zero | 91/100 |
| `nativeobs` | MetaDrive's 161-value observation | 93/100 |

## How to run

From the repository root, with the environment that trained `base`:

```powershell
.\baseline_waypoint\.venv\Scripts\python.exe -B -m crosscheck.run_all
```

This trains the six missing models two at a time, tests all seven and writes the table. Measured on Marcos's laptop on
battery: about 160 decisions per second per run, so roughly 3 hours per pair of models and 8 to 9 hours for all six. The December 6-7 run took 9 h 50 min, with other programs open.
Finished models are skipped, so
the same command continues after a stop; a run that was cut off starts again from zero (its files are kept under
another name). Logs are in `results/logs/`. Keep the computer awake.

One model at a time:

```powershell
.\baseline_waypoint\.venv\Scripts\python.exe -B -m crosscheck.train mdreward
```

```powershell
.\baseline_waypoint\.venv\Scripts\python.exe -B -m crosscheck.evaluate
```

Checks (about 4 minutes):

```powershell
.\baseline_waypoint\.venv\Scripts\python.exe -B -m unittest crosscheck.test_crosscheck
```

## Test

- **Test set:** 100 episodes, 25 per goal, seeds 120,000-120,099, the same for every HighwayEnv model. It is used only
  for the final 1.5M checkpoint. `base` is tested on it too, so its number here can differ from its earlier 96%.
- **During training:** every 250k decisions on `base`'s own monitoring seeds (10,000-10,099). Learning curves only.
- **Actions:** deterministic for the main table, sampled in the last column of the second table.

## What is copied exactly, and what is not

| Part | Status |
|---|---|
| Task, actions, network, dropout | `base`'s saved configuration; read from its JSON file, not retyped |
| Reward H | from `stage_env.py` (method H). **Assumption:** the near-goal bonus counts this task's three success checks (along, across, speed), since the code of the MetaDrive rebuild is not published yet |
| RLlib PPO | batch, passes, learning rate, clipping, loss weights, adaptive KL penalty and RLlib's value-loss clip. Initialisation, Adam epsilon, advantage normalisation and time-limit handling stay Stable-Baselines3's, because they did not change between MetaDrive's `base` and `mdppo` either |
| 161-value observation | same fields and scales. Approximated: the route (a virtual 1 km road of 16 blocks) and steering and throttle (the commands of HighwayEnv's built-in controller). Junction flags are 0 |
| Henry's reward | `ours` in `track_b`. The half-and-half split follows Track B's B2 (2M + 2M there) |

## How to read the table

- Compare **down a column**: which change helps or hurts inside one simulator.
- **Across a row** more than the simulator differs: the actions (5 choices vs steering and throttle), leaving the road
  (impossible in HighwayEnv), the test episodes and the training seed.
- One training seed per model. The intervals cover the 100 test episodes, not a second training run.

MetaDrive numbers are in [`metadrive_results.json`](metadrive_results.json), copied by hand from hanjook's document.
Henry's reward has no known MetaDrive run; add it there in the same format and run `crosscheck.compare`.

## Files

| File | What it does |
|---|---|
| `setups.py` | the seven setups |
| `environment.py` | the task with the reward and observation options |
| `metadrive_observation.py` | the 161 values |
| `rllib_ppo.py` | PPO with RLlib's loss |
| `train.py`, `run_all.py` | train one model, or all that are missing |
| `episodes.py`, `evaluate.py`, `compare.py` | test set, testing, table |
