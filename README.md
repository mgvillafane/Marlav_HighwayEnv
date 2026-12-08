# Marlav_HighwayEnv

*Formerly HighwayEnv-Automaton.* Capstone research on driving policies in
[highway-env](https://github.com/Farama-Foundation/HighwayEnv) that follow a sequence of tasks given by an
automaton (a DFA), without resets between tasks. The work started with hand-written DFAs over a symbolic state
alphabet, moved to PPO policies that reach a slot next to a moving car, and now trains one policy on random
sequences of six tasks. The DFA is not yet an input to the policy; see section 1 of the documentation.

**Start here**

- **This page**: every stage in order, its folder, status and best result; where things stand; next steps.
- [`docs/REPO_DOCUMENTATION.md`](docs/REPO_DOCUMENTATION.md): the commit timeline, how the environment
  parameters and the reward changed, results by stage, and a glossary (section 10).
  [`docs/HighwayEnv_Automaton_repo_overview.pptx`](docs/HighwayEnv_Automaton_repo_overview.pptx) is a
  15-slide summary of it.
- [`SHARED_BASELINE.md`](SHARED_BASELINE.md): the proposal for where the project converges (not agreed yet).
  One baseline (`task_wrapper/`), one set of comparison rules, and the seed registry.

## Progress by stage

Stages are listed in the order they started. Dates are 2026. Demo videos for every stage, and one watch list of the same six-task episodes driven by each six-task model: [`demos/`](demos/README.md).

| # | Stage | Folder | Dates | Owner | Status | Best result (linked to its source) | Read first |
|---|---|---|---|---|---|---|---|
| 1 | Symbolic layer: state alphabet, guarded tasks, task DFAs (V1–V4) | [`DFA_research/`](DFA_research/) | Sep 30 – Oct 26 | Marcos | Finished | All 15 V4 scenes accept under `mainV4.py --verify` (scripted controllers, no learning) | [README](DFA_research/README.md) |
| 2 | DQN on native `highway-fast-v0` | [`baseline_DQN/`](baseline_DQN/) | Nov 2 – 15 | Marcos | Finished | [62.8% survive 30 s](baseline_DQN/results/quickstart_comparison/REPORT.md), 5 seeds (random actions 8%) | [README](baseline_DQN/README.md) |
| 3 | PPO to a fixed waypoint | [`baseline_waypoint/`](baseline_waypoint/) | Nov 2 – 22 | Marcos | Finished | [94% success](baseline_waypoint/README.md) (random 34%) | [README](baseline_waypoint/README.md) |
| 4 | PPO to a slot of a moving car (FRONT, BACK, LEFT, RIGHT) in 8-car traffic | [`baseline_dynamic_waypoint/`](baseline_dynamic_waypoint/) | Nov 2 – 4 | Henry | Finished; its environment is the base of every later stage | [52–56% success](baseline_dynamic_waypoint/RESULTS.md); FRONT 0 of 15 | [RESULTS](baseline_dynamic_waypoint/RESULTS.md) |
| 5 | Reach study: one change per arm, 8 paired seeds | [`baseline_dynamic_reach/`](baseline_dynamic_reach/) | Nov 8 – Dec 3 | Henry | **Frozen** (PR #4) | [89.5% reached, score +0.791](baseline_dynamic_reach/EXPERIMENT_NOTES.md), level with the scripted driver; 89.3% with a 1 s hold (Step 10c) | [Notes](baseline_dynamic_reach/EXPERIMENT_NOTES.md) (current); [REPORT](baseline_dynamic_reach/REPORT.md) (through Step 9) |
| 6 | Single-car line: one traffic car, four slots | [`baseline_simple_waypoint/`](baseline_simple_waypoint/), then `single_car.py` in [`baseline_dynamic_waypoint/`](baseline_dynamic_waypoint/) | Nov 15 – 22 | Marcos | Finished | 27% on a strict test, then [95–96% with route guidance](baseline_dynamic_waypoint/RESULTS.md); FRONT 14 of 18 | [RESULTS](baseline_dynamic_waypoint/RESULTS.md) |
| 7 | Task sequences: fixed plans, then 6 random tasks, then mixed static/dynamic goals | [`task_wrapper/`](task_wrapper/) | Nov 22 – Dec 4 | Marcos | **Active; proposed shared baseline** | [54.7% of 300 held-out episodes finish all 6 tasks](task_wrapper/results/ppo_mixed_static20_dynamic80_continue_seed7_3m/holdout_mixed.json) (1 training seed; test seeds reused) | [README](task_wrapper/README.md) |
| 8 | Shared baseline proposal | [`SHARED_BASELINE.md`](SHARED_BASELINE.md) | Dec 3 – 4 | Henry | Proposed; Marcos to mark each decision. Checks of the current recipe added Dec 4 (section 4) | — | — |
| 9 | Track B: rewards and conditioning on the shared baseline; B1 = our reward function vs Marcos's, from scratch; B2 = ours trained success first; B3 = plus practice starts in round 1; B4 = practice starts where a task ends (not adopted); 5 paired seeds | [`track_b/`](track_b/) | Dec 5 – | Henry | **Active**; B1–B4 done, B5 proposed | [B3: practice starts 60.0% against B2's 40.1% and Marcos's 18.4% all-six](track_b/results/b3/comparison.md) (300 fresh episodes, 5 paired seeds, from scratch, 4M steps; +19.9 points [+4.6, +35.2] over B2); crashes 35% against 51% (not significant) | [Notes](track_b/EXPERIMENT_NOTES.md) |

The best results use different tasks, success tests, test sets and numbers of training seeds, so compare them
within a stage, not across stages. Section 7 of [`docs/REPO_DOCUMENTATION.md`](docs/REPO_DOCUMENTATION.md)
gives each by stage; section 8 lists the `task_wrapper` test seeds.

## Where things stand (2026-12-04)

- **Working baseline (proposed, not agreed):** `task_wrapper/` on top of `baseline_dynamic_waypoint/`. One
  traffic car, six tasks per episode with STATIC goals (fixed points) in 20% of draws, 88 inputs (80 numbers
  plus an 8-number embedding of the current task).
- **Latest model:** `task_wrapper/results/ppo_mixed_static20_dynamic80_continue_seed7_3m`, 10.5M lifetime
  steps. 54.7% of 300 held-out mixed episodes finish all six tasks; 40% when all six tasks are STATIC, 58% when
  none are. This is one training seed, and the test seeds had already been used for the 4M run it continued,
  so it is not a fresh test under the proposed rule 1.7.
- **Where it fails:** collisions end 41% of episodes, timeouts 4.3%. LEFT is the weakest task (69.5% per
  attempt; 30.5% of its attempts crash).
- **Decision pending:** Marcos marks each decision in `SHARED_BASELINE.md` (1.1–3.4) *agree* or *change*.
- **Open issues:** section 9 of [`docs/REPO_DOCUMENTATION.md`](docs/REPO_DOCUMENTATION.md).

## Next steps

Owners and dates are not set yet; add them here when they are agreed.

1. **Decide:** mark each `SHARED_BASELINE.md` decision agree or change; decision 3.4 defines Track B's
   progress-conditioning ablation.
2. ~~**Register** the `task_wrapper` test ranges as spent~~: done 2026-12-04 in the seed registry of
   `SHARED_BASELINE.md` (20,000–20,599, 30,000–30,599, 31,000–31,099); 40,000–40,299 is reserved for B1.
3. **Replicate** the mixed baseline on 5 training seeds, as the control for every later comparison. B1's `his` arm does this
   from scratch (5 seeds, 4M steps).
4. **Collisions:** the main open problem; start with LEFT.
5. **Storage:** `main` now holds 276 model files (about 301 MB); decide on Git LFS or a size rule for future
   runs.
6. **Fix or retire** the two old failing tests in `baseline_dynamic_waypoint/test_environment.py`.
7. **Track B:** B3 done: our reward, trained success first with practice starts in round 1, reaches 60.0% all-six
   against B2's 40.1% and Marcos's 18.4%, and is Track B's recipe. Every policy, his included, still steers into
   the car when a task ends beside it and the next target lies across its lane. B4 (practice starts where a task
   ends) did not fix it (53.4% against B3's 56.3%; crossings 0 of 249), and sampled actions do not either. B5,
   practising the failing hand-overs directly, is proposed ([`track_b/`](track_b/)).
8. **Bug fix:** report a task timeout as `terminated`, not `truncated` (`SHARED_BASELINE.md`, 4.2).

Later: 8-car traffic as one change on the agreed baseline (after the mid-point check-in); MetaDrive rewards
(Step 10d) and conditioning on progress or a DFA state (Step 10f) as Track B, both described in
[`baseline_dynamic_reach/STEP10_PLAN.md`](baseline_dynamic_reach/STEP10_PLAN.md).

## Other folders and files

| Path | What it is |
|---|---|
| [`demos/`](demos/README.md) | Demo videos by stage, and the six-task watch list (`demos/six_tasks.py`) |
| [`docs/`](docs/) | Repository documentation and the overview deck |
| [`reports/`](reports/) | `technical_setup_core_experiments/`: the technical-setup PDF and the script that builds it |
| [`archive/`](archive/) | Unused dynamic-waypoint checkpoints moved out on 2026-11-22, with a manifest and `restore.ps1` |
| [`TENSORBOARD.md`](TENSORBOARD.md), [`monitor_training.py`](monitor_training.py) | Live TensorBoard for training runs; used by several stage folders |
| [`NEW_EXPERIMENT_EPISODES.md`](NEW_EXPERIMENT_EPISODES.md), [`record_experiment_episodes.py`](record_experiment_episodes.py) | Episode videos of the DQN and dynamic-waypoint runs; the video scripts import the recorder |

**Python environments:** each stage's README names the one it uses. `.venv` at the root runs
`DFA_research/`; most baseline folders use `baseline_waypoint/.venv`; `task_wrapper/.venv` (from
`task_wrapper/requirements-training.txt`) is the one the shared baseline proposes (decision 1.3).

**Why the stage folders keep their names:** the Python packages import each other by folder name
(`baseline_dynamic_waypoint.environment`, `task_wrapper.mixed_goals`), and saved PPO checkpoints store those
module paths. Renaming or nesting a folder would break older models and scripts, so the order lives in the
table above instead of in folder names.

## Keeping this page current

1. **One copy of each result:** a stage's best result lives in the table above, linked to the file it comes
   from. Other documents link here instead of restating it.
2. **New stage:** create a folder with a `README.md` that states the question, the environment and reward,
   how to run it, and the results; then add a row.
3. **Status, result or next step changes:** update this page in the same commit.
4. **New test seed range:** add it to the seed registry in `SHARED_BASELINE.md` before using it.
5. **Timeline:** add a line to section 4 of `docs/REPO_DOCUMENTATION.md` for each change merged into `main`.
