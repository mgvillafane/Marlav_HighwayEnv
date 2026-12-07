# Demos by stage

One place to watch how the driving policy has progressed, oldest stage first. Each link opens a recording that
already sits in that stage's folder, so nothing here is re-run. The six-task stages also share a **watch list**:
the same episodes driven by every stage's final model, in [`six_tasks/README.md`](six_tasks/README.md).

Results are each stage's best, as in the [progress table](../README.md#progress-by-stage). Each stage changed the
task and the success test, so they cannot be compared across rows.

| Stage | Dates (2026) | Best result | What to watch | Videos |
|---|---|---|---|---|
| DFA research | Sep 30 – Oct 26 | All 15 scripted scenes accepted | No learning and no video: scripted scenes checked by the automaton | [`DFA_research/`](../DFA_research/README.md) |
| DQN | Nov 2 – 15 | 62.8% survive 30 s (random actions: 8%) | 12 fresh episodes of training seed 0: 6 last the 30 s, 6 crash | [all 12](../baseline_DQN/results/quickstart_seed0_more_20261111/all_12_episodes.mp4), [list](../baseline_DQN/results/quickstart_seed0_more_20261111/EPISODES.md) |
| Static waypoint | Nov 2 – 22 | 94% | PPO driving to a fixed point, with lane changes | [1](../baseline_waypoint/results/visualization/episode_01.mp4), [2](../baseline_waypoint/results/visualization/episode_02.mp4), [3](../baseline_waypoint/results/visualization/episode_03.mp4) |
| Dynamic waypoint | Nov 2 – 4 | 52–56%; FRONT 0 of 15 | Reach and hold a slot of a moving car in 8-car traffic; one episode per slot, 1M steps, 5 s hold | [FRONT](../baseline_dynamic_waypoint/results/videos_hold5s_1m_shaped/episode_01_front.mp4), [BACK](../baseline_dynamic_waypoint/results/videos_hold5s_1m_shaped/episode_02_back.mp4), [LEFT](../baseline_dynamic_waypoint/results/videos_hold5s_1m_shaped/episode_03_left.mp4), [RIGHT](../baseline_dynamic_waypoint/results/videos_hold5s_1m_shaped/episode_04_right.mp4) |
| Reach study | Nov 8 – Dec 3 | 89.5% reached, 10.4% crash | The study's own watch list (every step and the scripted driver on the same episodes); the adopted recipe's examples; chained goals | [watch list](../baseline_dynamic_reach/results/examples/README.md), [adopted recipe](../baseline_dynamic_reach/results/examples/O3_c1w0t4_n256_seed7/), [chains](../baseline_dynamic_reach/results/chains/demos/) |
| Single-car line | Nov 15 – 22 | 95–96%; FRONT 14 of 18 | FRONT: pass the car and pull in ahead of it; LEFT and RIGHT; the FRONT failures | [FRONT](../baseline_dynamic_waypoint/results/ppo_maneuver69_timeout10_dropout005_scratch_seed7_2m/videos/front_success/README.md), [LEFT/RIGHT](../baseline_dynamic_waypoint/results/ppo_maneuver69_timeout10_dropout005_scratch_seed7_2m/videos/left_right/README.md), [FRONT failures](../baseline_dynamic_waypoint/results/ppo_maneuver69_timeout10_dropout005_scratch_seed7_2m/videos/FRONT_FAILURES.md) |
| Task wrapper | Nov 22 – Dec 4 | 54.7% finish all six | A fixed plan BACK → RIGHT → FRONT; six random tasks in a row by the three task-wrapper models | [BACK → RIGHT → FRONT](../task_wrapper/results/right/sequence.mp4), [watch list](six_tasks/README.md) (rows TW1–TW3) |
| Track B | Dec 4 – 6 | 60.0% finish all six (current reward, same training: 18.4%) | B3 finishing all six, dropping back for BACK; B3's hand-over crash; the current reward on the same episode; B1–B3 and the control on the watch list | [B3 demos](../track_b/results/b3/demos/README.md), [watch list](six_tasks/README.md) |

## What the watch list shows so far

Single episodes, for watching, not rates (the rates are in each stage's notes):
- **Episode 10,000** (no selection): TW1–TW3, B2 and B3 finish all six (TW1 on its own task list). The current reward's 4M control times out on the
  sixth task; B1 never finishes its first.
- **Episode 10,008** (a LEFT → RIGHT crossing at the end): TW2, TW3 and B3 all crash 0.3 s after LEFT switches to
  RIGHT. So the latest task-wrapper model shows the same hand-over failure as Track B, at least here.
- **B1** finishes no task in any of the three episodes: from scratch, the simple reward learns to wait.

## Adding a stage

- **A six-task model:** add a line to `STAGES` in [`six_tasks.py`](six_tasks.py) and run
  `python -B demos/six_tasks.py` from the repository root (about 1 minute; read-only). Every replay is checked against
  the model's saved final evaluation, so a model needs `evaluation_episodes.csv` on 10,000–10,099.
- **Any other stage:** record the video in the stage's own folder, then add a row to the table above.
