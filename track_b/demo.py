"""Record demo videos of B3's final model, and of the current reward's model, on B3's test episodes.

    python -B track_b/demo.py [--seed 7]

Read-only: nothing is trained, and the episodes are replays of the final test (seeds 42,000–42,299, already scored).
Episodes are picked from the test records by fixed rules, so the choice is not made by looking at videos:
  1. b3_all_six      B3's first all-six success with a PASS task and BACK right after FRONT or a PASS task
                     (dropping back, the skill practice starts taught).
  2. b3_handover     B3's first episode that ends crossing from LEFT to RIGHT or back (the main remaining failure).
  3. current_reward  the current reward's model (B1 `his`, same training seed) on episode 1's seed.
Each replay is recorded by task_wrapper.analyze_run.record_random (deterministic actions, the test's episode seed),
which also checks that it matches the test record (success, tasks completed and time).
Writes track_b/results/b3/demos/<name>/ (random_tasks.mp4, start, task and final PNGs, episode.json) and
track_b/results/b3/demos/README.md.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from track_b.stages import RESULTS, model_path, run_dir

FIRST_SEED = 42_000
PASSES = ("pass_left", "pass_right")


def task(attempt):
    return "static" if attempt["goal_type"] == "static" else attempt["slot"]


def episodes(name):
    attempts = json.loads((run_dir(name) / f"test_{FIRST_SEED}_task_attempts.json").read_text())
    by_seed = {}
    for attempt in attempts:
        by_seed.setdefault(attempt["seed"], []).append(attempt)
    with (run_dir(name) / f"test_{FIRST_SEED}_episodes.csv").open(newline="") as handle:
        rows = {int(row["seed"]): row for row in csv.DictReader(handle)}
    return by_seed, rows


def pick(name):
    by_seed, rows = episodes(name)
    all_six = handover = None
    for seed in sorted(by_seed):
        tasks = [task(a) for a in by_seed[seed]]
        if all_six is None and int(rows[seed]["success"]) and any(t in PASSES for t in tasks) and any(
                t == "back" and tasks[i - 1] in ("front", *PASSES) for i, t in enumerate(tasks) if i > 0):
            all_six = seed
        last = by_seed[seed][-1]
        if handover is None and len(tasks) > 1 and last["collision"] and {tasks[-2], tasks[-1]} == {"left", "right"}:
            handover = seed
    return all_six, handover, rows, by_seed


def label(name):
    return {"b3": "B3: simple reward, success first + practice starts",
            "his": "Current reward, same training (4M steps)"}["b3" if "_b3_" in name else "his"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=7, help="Training seed of the models to show.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from stable_baselines3 import PPO
    from task_wrapper.analyze_run import record_random

    b3, his = f"trackb_b3_r2_seed{args.seed}", f"trackb_b1_his_seed{args.seed}"
    all_six, handover, b3_rows, b3_attempts = pick(b3)
    his_attempts, his_rows = episodes(his)
    plan = [("b3_all_six", b3, all_six, b3_rows, b3_attempts,
             "B3, all six tasks done, including dropping back for BACK"),
            ("b3_handover", b3, handover, b3_rows, b3_attempts,
             "B3, the hand-over failure: crossing from LEFT to RIGHT or back"),
            ("current_reward", his, all_six, his_rows, his_attempts,
             "The current reward's model on the same episode as video 1")]
    out = RESULTS / "b3" / "demos"
    lines = ["# B3 demo videos", "",
             f"Replays of test episodes {FIRST_SEED:,}–{FIRST_SEED + 299:,} (already scored) by the frozen final models "
             f"of training seed {args.seed}, deterministic actions. Made by [`track_b/demo.py`](../../../demo.py), "
             "which picks the episodes by fixed rules and checks each replay against its test record.", "",
             "| Video | Model | Episode seed | Tasks, in order | Outcome |", "|---|---|---:|---|---|"]
    for folder, name, seed, rows, attempts, title in plan:
        if seed is None:
            print(f"{folder}: no episode matches the rule; skipped")
            continue
        model = PPO.load(model_path(name), device="cpu")
        configuration = json.loads((run_dir(name) / "run.json").read_text())["environment"]
        episode = record_random(model, configuration, out / folder, seed=seed, expected=rows[seed],
                                model_label=label(name) + f", training seed {args.seed}")
        drawn = " → ".join(task(a).upper().replace("_", " ") for a in attempts[seed])
        done = episode["completed_tasks"]
        tasks_done = f"{done} task" + ("" if done == 1 else "s")
        outcome = ("all six done" if episode["success"] else
                   f"crash after {tasks_done}" if episode["collision"] else
                   f"timeout after {tasks_done}" if episode["timeout"] else
                   f"ended after {tasks_done}")
        lines.append(f"| [{title}]({folder}/random_tasks.mp4) | {label(name)} | {seed:,} | {drawn} | "
                     f"{outcome}, {episode['elapsed_seconds']:.1f} s |")
        print(f"{folder}: seed {seed}, {drawn}: {outcome}", flush=True)
    lines += ["", "Each folder also has `start.png`, one `task_N.png` per finished task, `final.png` and "
              "`episode.json` (the trace and the configuration)."]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out / 'README.md'}")


if __name__ == "__main__":
    main()
