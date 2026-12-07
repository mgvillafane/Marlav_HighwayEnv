# B3 demo videos

Replays of test episodes 42,000–42,299 (already scored) by the frozen final models of training seed 7, deterministic actions. Made by [`track_b/demo.py`](../../../demo.py), which picks the episodes by fixed rules and checks each replay against its test record.

| Video | Model | Episode seed | Tasks, in order | Outcome |
|---|---|---:|---|---|
| [B3, all six tasks done, including dropping back for BACK](b3_all_six/random_tasks.mp4) | B3: simple reward, success first + practice starts | 42,008 | FRONT → BACK → FRONT → STATIC → LEFT → PASS LEFT | all six done, 38.7 s |
| [B3, the hand-over failure: crossing from LEFT to RIGHT or back](b3_handover/random_tasks.mp4) | B3: simple reward, success first + practice starts | 42,002 | LEFT → STATIC → PASS LEFT → LEFT → LEFT → RIGHT | crash after 5 tasks, 16.3 s |
| [The current reward's model on the same episode as video 1](current_reward/random_tasks.mp4) | Current reward, same training (4M steps) | 42,008 | FRONT → BACK | timeout after 1 task, 30.4 s |

Each folder also has `start.png`, one `task_N.png` per finished task, `final.png` and `episode.json` (the trace and the configuration).
