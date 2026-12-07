# Six-task watch list

The same episodes, driven by the final model of every six-task stage (training seed 7, deterministic actions). Written by [`six_tasks.py`](../six_tasks.py); do not edit by hand. Read-only: nothing is trained and no test seeds are used. The episodes are monitoring episodes 10,000–10,099, on which every model already has a saved final evaluation, and each replay is checked against it.

An episode's six tasks depend on its seed alone, so the episodes were chosen from the tasks, not from any result:

| Episode | Six tasks, in order | Why it is on the list |
|---:|---|---|
| 10,000 | FRONT → LEFT → LEFT → STATIC → STATIC → PASS LEFT | The first monitoring episode (no selection) |
| 10,002 | PASS LEFT → LEFT → FRONT → BACK → STATIC → PASS LEFT | First with every kind of task: dropping back for BACK, a side task, a PASS and a STATIC |
| 10,008 | PASS LEFT → BACK → PASS LEFT → FRONT → LEFT → RIGHT | First with a crossing: LEFT then RIGHT or RIGHT then LEFT |

Task wrapper 1 trained without STATIC tasks, so it draws a different list on the same seed: 10,000: FRONT → PASS LEFT → FRONT → LEFT → PASS RIGHT → LEFT; 10,002: RIGHT → RIGHT → PASS LEFT → LEFT → PASS LEFT → BACK; 10,008: LEFT → LEFT → PASS LEFT → BACK → BACK → LEFT.

Outcomes: ✓ all six done; otherwise how the episode ended and how many tasks were done. "Monitoring" is all-six success on the 100 monitoring episodes, which are not a test set: compare stages with the test results in the experiment notes.

| Stage | Training | Monitoring: all six | 10,000 | 10,002 | 10,008 |
|---|---|---:|---|---|---|
| Task wrapper 1: six random tasks, from scratch (`ppo_random6_scratch_seed7_4m`) | Current reward, 4M steps, no STATIC tasks, 86 inputs | 13% | [✓](10000/tw1_random_scratch/random_tasks.mp4) 25 s | [timeout, 0/6](10002/tw1_random_scratch/random_tasks.mp4) 20 s | [timeout, 3/6](10008/tw1_random_scratch/random_tasks.mp4) 29 s |
| Task wrapper 2: 20% STATIC tasks added (`ppo_mixed_static20_dynamic80_seed7_4m`) | From TW1's 3.5M checkpoint, 4M more steps, γ 0.995, optimizer reset | 54% | [✓](10000/tw2_mixed/random_tasks.mp4) 23 s | [crash, 4/6](10002/tw2_mixed/random_tasks.mp4) 31 s | [crash, 5/6](10008/tw2_mixed/random_tasks.mp4) 32 s |
| Task wrapper 3: the latest model (`ppo_mixed_static20_dynamic80_continue_seed7_3m`) | TW2 + 3M steps (10.5M in all); 54.7% all six on its own test | 49% | [✓](10000/tw3_latest/random_tasks.mp4) 24 s | [crash, 5/6](10002/tw3_latest/random_tasks.mp4) 30 s | [crash, 5/6](10008/tw3_latest/random_tasks.mp4) 31 s |
| Current reward, Track B control (`trackb_b1_his_seed7`) | From scratch, 4M steps, Track B settings | 15% | [timeout, 5/6](10000/current_4m/random_tasks.mp4) 41 s | [timeout, 3/6](10002/current_4m/random_tasks.mp4) 41 s | [timeout, 1/6](10008/current_4m/random_tasks.mp4) 26 s |
| B1: simple reward (`trackb_b1_ours_seed7`) | From scratch, 4M steps | 0% | [timeout, 0/6](10000/b1/random_tasks.mp4) 20 s | [timeout, 0/6](10002/b1/random_tasks.mp4) 20 s | [timeout, 0/6](10008/b1/random_tasks.mp4) 20 s |
| B2: + success first (`trackb_b2_r2_seed7`) | 2M success-only, then 2M with crash and time costs | 29% | [✓](10000/b2/random_tasks.mp4) 31 s | [crash, 3/6](10002/b2/random_tasks.mp4) 19 s | [crash, 1/6](10008/b2/random_tasks.mp4) 10 s |
| B3: + practice starts (`trackb_b3_r2_seed7`) | As B2, with practice starts in half of the first 2M | 56% | [✓](10000/b3/random_tasks.mp4) 24 s | [crash, 4/6](10002/b3/random_tasks.mp4) 28 s | [crash, 5/6](10008/b3/random_tasks.mp4) 29 s |

Each episode folder also has `start.png`, one `task_N.png` per finished task, `final.png` and `episode.json` (the trace and the configuration).
