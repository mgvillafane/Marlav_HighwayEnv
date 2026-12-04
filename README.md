# Marlav_HighwayEnv

Capstone research on driving policies in [highway-env](https://github.com/Farama-Foundation/HighwayEnv) that
follow a sequence of tasks given by an automaton (a DFA), without resets between tasks. The work started with
hand-written DFAs over a symbolic state alphabet, moved to PPO policies that reach a slot next to a moving car,
and now trains one policy on random sequences of six tasks.

**Start here**

- **This page**: every stage in order, its folder, status and best result.
- [`docs/REPO_DOCUMENTATION.md`](docs/REPO_DOCUMENTATION.md): the commit timeline, how the environment
  parameters and the reward changed, and results by stage.
  [`docs/HighwayEnv_Automaton_repo_overview.pptx`](docs/HighwayEnv_Automaton_repo_overview.pptx) is the same
  material as 15 slides.
- [`SHARED_BASELINE.md`](SHARED_BASELINE.md): where the project converges. One baseline (`task_wrapper/`),
  one set of comparison rules, and the seed registry.

## Progress by stage

Stages are listed in the order they started. Dates are 2026.

| # | Stage | Folder | Dates | Owner | Status | Best result | Read first |
|---|---|---|---|---|---|---|---|
| 1 | Symbolic layer: state alphabet, guarded tasks, task DFAs (V1–V4) | [`DFA_research/`](DFA_research/) | Sep 30 – Oct 26 | Marcos | Finished | All 15 V4 scenes accept (scripted controllers, no learning) | [README](DFA_research/README.md) |
| 2 | DQN on native `highway-fast-v0` | [`baseline_DQN/`](baseline_DQN/) | Nov 2 – 15 | Marcos | Finished | 62.8% survive 30 s (random actions 8%) | [README](baseline_DQN/README.md) |
| 3 | PPO to a fixed waypoint | [`baseline_waypoint/`](baseline_waypoint/) | Nov 2 – 22 | Marcos | Finished | 94% success (random 34%) | [README](baseline_waypoint/README.md) |
| 4 | PPO to a slot of a moving car (FRONT, BACK, LEFT, RIGHT): multi-car, then single-car | [`baseline_dynamic_waypoint/`](baseline_dynamic_waypoint/) | Nov 2 – Dec 3 | Henry, then Marcos | **Base environment of every later stage** | Multi-car 52–56%; single-car (`single_car.py`) 95–96% | [README](baseline_dynamic_waypoint/README.md) |
| 5 | Reach study: one change per arm, 8 paired seeds | [`baseline_dynamic_reach/`](baseline_dynamic_reach/) | Nov 8 – Dec 3 | Henry | **Frozen** (PR #4) | 89.5% reached (adopted recipe); 89.3% with a 1 s hold | [REPORT](baseline_dynamic_reach/REPORT.md), [notes](baseline_dynamic_reach/EXPERIMENT_NOTES.md) |
| 6 | One traffic car, four slots | [`baseline_simple_waypoint/`](baseline_simple_waypoint/) | Nov 15 – 22 | Marcos | Finished; continued as `single_car.py` in stage 4 | 27% (strict 1 s hold, 15 s episodes) | [README](baseline_simple_waypoint/README.md) |
| 7 | Task sequences: fixed plans, then 6 random tasks, then mixed static/dynamic goals | [`task_wrapper/`](task_wrapper/) | Nov 22 – Dec 4 | Marcos | **Active; proposed shared baseline** | 54.7% of episodes complete all 6 tasks (mixed, 3M continuation) | [README](task_wrapper/README.md) |
| 8 | Shared baseline proposal | [`SHARED_BASELINE.md`](SHARED_BASELINE.md) | Dec 3 | Henry | Proposed; decisions not agreed yet | — | — |

Results are copied from each folder's README and saved evaluation files; section 7 of
[`docs/REPO_DOCUMENTATION.md`](docs/REPO_DOCUMENTATION.md) gives them with their test seeds.

## Where things stand (2026-12-04)

- **Baseline in use:** `task_wrapper/` on top of `baseline_dynamic_waypoint/`, 88 inputs, one traffic car, six
  tasks per episode with STATIC goals in 20% of draws.
- **Latest model:** `task_wrapper/results/ppo_mixed_static20_dynamic80_continue_seed7_3m`, 10.5M lifetime
  steps. 54.7% all-six on 300 held-out mixed episodes; 40% static-only, 58% dynamic-only.
- **Waiting on:** agreement on the decisions in `SHARED_BASELINE.md` (5 paired seeds, one change per
  comparison, fresh test seeds), then 8-car traffic as one change on the agreed baseline.
- **Open issues:** section 9 of [`docs/REPO_DOCUMENTATION.md`](docs/REPO_DOCUMENTATION.md).

## Other folders and files

| Path | What it is |
|---|---|
| [`docs/`](docs/) | Repository documentation and the overview deck |
| [`reports/`](reports/) | `technical_setup_core_experiments/`: the technical-setup PDF and the script that builds it |
| [`archive/`](archive/) | Unused dynamic-waypoint checkpoints moved out on 2026-11-22, with a manifest and `restore.ps1` |
| [`TENSORBOARD.md`](TENSORBOARD.md), [`monitor_training.py`](monitor_training.py) | Live TensorBoard for training runs; used by several stage folders |
| [`NEW_EXPERIMENT_EPISODES.md`](NEW_EXPERIMENT_EPISODES.md), [`record_experiment_episodes.py`](record_experiment_episodes.py) | Episode videos of the DQN and dynamic-waypoint runs; the video scripts import the recorder |

**Python environments:** each stage's README names the one it uses. `.venv` at the root runs
`DFA_research/`; most baseline folders use `baseline_waypoint/.venv`; `task_wrapper/.venv` (from
`task_wrapper/requirements-training.txt`) is the one the shared baseline adopts (decision 1.3).

**Why the stage folders keep their names:** the Python packages import each other by folder name
(`baseline_dynamic_waypoint.environment`, `task_wrapper.mixed_goals`), and saved PPO checkpoints store those
module paths. Renaming or nesting a folder would break older models and scripts, so the order lives in the
table above instead of in folder names.

## Keeping this page current

1. **New stage:** create a folder with a `README.md` that states the question, the environment and reward,
   how to run it, and the results; then add a row to the table above.
2. **Status or best result changes:** update that row in the same PR.
3. **New test seed range:** add it to the seed registry in `SHARED_BASELINE.md` before using it.
4. **Timeline:** add a line to section 4 of `docs/REPO_DOCUMENTATION.md` for each merged PR.
