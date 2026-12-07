"""Record the six-task watch list: the same episodes, driven by the final model of every six-task stage.

    python -B demos/six_tasks.py

Read-only: nothing is trained and no test seeds are used. The episodes come from the monitoring range
10,000-10,099, on which every model below already has a saved final evaluation (`evaluation_episodes.csv`).
Each replay is checked against that record (success, tasks completed, time) by
task_wrapper.analyze_run.record_random, with deterministic actions.

The six tasks of an episode depend on its seed alone (a generator seeded with [seed, 917]), so the watch list
is chosen from the tasks, never from how any model did:
  first       10,000, the first monitoring episode (no selection)
  every_kind  the first seed whose six tasks include BACK right after FRONT or a PASS (dropping back),
              LEFT or RIGHT, a PASS and a STATIC
  crossing    the first seed with LEFT right after RIGHT or RIGHT right after LEFT (the hand-over from beside the car)
Task wrapper 1 trained without STATIC tasks, so on the same seed it draws a different list (shown in the table).

Writes demos/six_tasks/<episode seed>/<stage>/ (random_tasks.mp4, start, task and final PNGs, episode.json)
and demos/six_tasks/README.md.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from task_wrapper.task_distribution import TASKS  # noqa: E402

RESULTS, MODELS = ROOT / "task_wrapper/results", ROOT / "task_wrapper/models"
OUT = ROOT / "demos/six_tasks"
FIRST, LAST = 10_000, 10_099
PASSES = ("pass_left", "pass_right")

# (folder, run, label, how it was trained). Oldest first.
STAGES = [
    ("tw1_random_scratch", "ppo_random6_scratch_seed7_4m", "Task wrapper 1: six random tasks, from scratch",
     "Current reward, 4M steps, no STATIC tasks, 86 inputs"),
    ("tw2_mixed", "ppo_mixed_static20_dynamic80_seed7_4m", "Task wrapper 2: 20% STATIC tasks added",
     "From TW1's 3.5M checkpoint, 4M more steps, γ 0.995, optimizer reset"),
    ("tw3_latest", "ppo_mixed_static20_dynamic80_continue_seed7_3m", "Task wrapper 3: the latest model",
     "TW2 + 3M steps (10.5M in all); 54.7% all six on its own test"),
    ("current_4m", "trackb_b1_his_seed7", "Current reward, Track B control",
     "From scratch, 4M steps, Track B settings"),
    ("b1", "trackb_b1_ours_seed7", "B1: simple reward", "From scratch, 4M steps"),
    ("b2", "trackb_b2_r2_seed7", "B2: + success first", "2M success-only, then 2M with crash and time costs"),
    ("b3", "trackb_b3_r2_seed7", "B3: + practice starts", "As B2, with practice starts in half of the first 2M"),
]


def planned(seed, static_probability):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 917]))
    return ["static" if static_probability and rng.random() < static_probability
            else TASKS[int(rng.integers(len(TASKS)))] for _ in range(6)]


def watch_list():
    tasks = {seed: planned(seed, 0.2) for seed in range(FIRST, LAST + 1)}

    def every_kind(t):
        drop_back = any(t[i] == "back" and t[i - 1] in ("front", *PASSES) for i in range(1, 6))
        return drop_back and {"left", "right"} & set(t) and set(PASSES) & set(t) and "static" in t

    def crossing(t):
        return any({t[i - 1], t[i]} == {"left", "right"} for i in range(1, 6))

    chosen = [("first", FIRST, "The first monitoring episode (no selection)")]
    chosen.append(("every_kind", next(s for s in tasks if every_kind(tasks[s])),
                   "First with every kind of task: dropping back for BACK, a side task, a PASS and a STATIC"))
    chosen.append(("crossing", next(s for s in tasks if crossing(tasks[s])),
                   "First with a crossing: LEFT then RIGHT or RIGHT then LEFT"))
    return chosen


def name(task):
    return task.upper().replace("_", " ")


def records(run):
    with (RESULTS / run / "evaluation_episodes.csv").open(newline="") as handle:
        rows = {int(row["seed"]): row for row in csv.DictReader(handle)}
    assert sorted(rows) == list(range(FIRST, LAST + 1)), run
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from stable_baselines3 import PPO
    from task_wrapper.analyze_run import record_random

    episodes = watch_list()
    lines = ["# Six-task watch list", "",
             "The same episodes, driven by the final model of every six-task stage (training seed 7, deterministic "
             "actions). Written by [`six_tasks.py`](../six_tasks.py); do not edit by hand. Read-only: nothing is "
             f"trained and no test seeds are used. The episodes are monitoring episodes {FIRST:,}–{LAST:,}, on which "
             "every model already has a saved final evaluation, and each replay is checked against it.", "",
             "An episode's six tasks depend on its seed alone, so the episodes were chosen from the tasks, not from "
             "any result:", "", "| Episode | Six tasks, in order | Why it is on the list |", "|---:|---|---|"]
    for _, seed, why in episodes:
        lines.append(f"| {seed:,} | {' → '.join(name(t) for t in planned(seed, 0.2))} | {why} |")
    lines += ["", "Task wrapper 1 trained without STATIC tasks, so it draws a different list on the same seed: "
              + "; ".join(f"{seed:,}: {' → '.join(name(t) for t in planned(seed, 0))}" for _, seed, _ in episodes)
              + ".", "",
              "Outcomes: ✓ all six done; otherwise how the episode ended and how many tasks were done. "
              "\"Monitoring\" is all-six success on the 100 monitoring episodes, which are not a test set: compare "
              "stages with the test results in the experiment notes.", ""]
    header = "| Stage | Training | Monitoring: all six | " + " | ".join(f"{seed:,}" for _, seed, _ in episodes) + " |"
    lines += [header, "|---|---|---:|" + "---|" * len(episodes)]
    for folder, run, label, training in STAGES:
        rows = records(run)
        configuration = json.loads((RESULTS / run / "run.json").read_text())["environment"]
        static_probability = float(configuration["goal_config"]["task_distribution"].get("static_probability") or 0)
        model = PPO.load(MODELS / f"{run}.zip", device="cpu")
        monitoring = sum(int(row["success"]) for row in rows.values())
        cells = []
        for key, seed, _ in episodes:
            episode = record_random(model, configuration, OUT / str(seed) / folder, seed=seed, expected=rows[seed],
                                    model_label=label)
            assert [d["slot"] for d in episode["sampled_tasks"]] == planned(seed, static_probability)[
                :len(episode["sampled_tasks"])], (run, seed)
            done = episode["completed_tasks"]
            outcome = ("✓" if episode["success"] else
                       f"crash, {done}/6" if episode["collision"] else
                       f"timeout, {done}/6" if episode["timeout"] else f"ended, {done}/6")
            cells.append(f"[{outcome}]({seed}/{folder}/random_tasks.mp4) {episode['elapsed_seconds']:.0f} s")
            print(f"{folder} {seed}: {outcome}", flush=True)
        lines.append(f"| {label} (`{run}`) | {training} | {monitoring}% | " + " | ".join(cells) + " |")
    lines += ["", "Each episode folder also has `start.png`, one `task_N.png` per finished task, `final.png` and "
              "`episode.json` (the trace and the configuration)."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
