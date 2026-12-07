"""Where six-task training practice starts, from saved training and monitoring records. Read-only.

    python -B track_b/checks/practice_share.py

A task is drawn only after the previous one succeeds, so an episode's first task starts from the episode's start
(ego 35 m behind its car, or a practice start in B3's and B4's round 1) and every later task starts where the task
before it ended. Writes track_b/results/practice_share.json and practice_share.md:
  1. training task attempts by where they start, per group of runs and per 500k steps (training_episodes.csv);
  2. an estimate of how many of them were crossings (LEFT then RIGHT, or RIGHT then LEFT);
  3. crossings at every monitoring checkpoint (natural starts, episodes 10,000-10,099, deterministic);
  4. the exact share of six-task lists that hold a crossing or BACK right after LEFT or RIGHT.
Nothing is simulated and no test seeds are used. Runs still training are skipped.
"""
import csv
from itertools import product
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from track_b.stages import RESULTS, STAGES, run_dir, run_name

WINDOW = 500_000
TASK_KINDS = ("front", "back", "left", "right", "pass_left", "pass_right")
# Marcos's task-wrapper runs (one seed each), then every Track B arm (five seeds each).
GROUPS = (("TW1: Marcos, random tasks from scratch (4M)", ("ppo_random6_scratch_seed7_4m",)),
          ("TW3: Marcos's latest (TW2 + 3M)", ("ppo_mixed_static20_dynamic80_continue_seed7_3m",))) + tuple(
    (f"{stage.upper()} {arm}", tuple(run_name(stage, arm, seed) for seed in STAGES[stage]["seeds"]))
    for stage, arm in (("b1", "his"), ("b1", "ours"), ("b2", "r1"), ("b2", "r2"), ("b3", "r1"), ("b3", "r2"),
                       ("b4", "r1"), ("b4", "r2")))


def attempts(row):
    """Task attempts in one training episode: six if it finished all six, else the tasks done plus the one failed."""
    return 6 if int(row["success"]) else int(row["completed_tasks"]) + 1


def static_probability(run):
    configuration = json.loads((run_dir(run) / "run.json").read_text())["environment"]
    return float(configuration["goal_config"]["task_distribution"].get("static_probability") or 0)


def crossing_share(p):
    """Share of (previous, next) task pairs that are a crossing, when every draw is STATIC with probability p and
    otherwise one of the six dynamic tasks uniformly. Used as an estimate for training, where it assumes LEFT and
    RIGHT finish as often as the other tasks."""
    q = (1 - p) / 6
    return 2 * q * q


def list_shares(p):
    """Exact share of six-task lists with a crossing, with BACK right after LEFT or RIGHT, and with either.
    Each draw is independent: STATIC with probability p, else one of the six dynamic tasks uniformly."""
    kinds = ("static",) + TASK_KINDS
    weights = (p,) + ((1 - p) / 6,) * 6
    shares = {"crossing": 0.0, "back_after_side": 0.0, "either": 0.0}
    for draw in product(range(len(kinds)), repeat=6):
        weight = 1.0
        for index in draw:
            weight *= weights[index]
        if not weight:
            continue
        tasks = [kinds[index] for index in draw]
        cross = any({tasks[i - 1], tasks[i]} == {"left", "right"} for i in range(1, 6))
        back = any(tasks[i] == "back" and tasks[i - 1] in ("left", "right") for i in range(1, 6))
        shares["crossing"] += weight * cross
        shares["back_after_side"] += weight * back
        shares["either"] += weight * (cross or back)
    return shares


def kind(attempt):
    if attempt.get("goal_type") == "static":
        return "STATIC"
    return "PASS" if attempt["slot"].startswith("pass_") else attempt["slot"].upper()


def training(runs):
    """Episodes, first-task attempts and later attempts, in all and per 500k-step window, pooled over runs."""
    windows, episodes, later = {}, 0, 0
    for run in runs:
        with (run_dir(run) / "training_episodes.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        # The last update can run a little past the requested steps; count it in the last full window.
        last = max(1, round(int(rows[-1]["timesteps"]) / WINDOW)) - 1
        for row in rows:
            window = min(int(row["timesteps"]) // WINDOW, last)
            first, rest = windows.get(window, (0, 0))
            windows[window] = (first + 1, rest + attempts(row) - 1)
            episodes += 1
            later += attempts(row) - 1
    return episodes, later, [windows[w] for w in sorted(windows)]


def monitoring_crossings(runs):
    """[(step, attempted, succeeded, crashed)] of crossings at every monitoring checkpoint, pooled over runs."""
    steps = sorted({int(path.name.split("_")[1]) for run in runs
                    for path in run_dir(run).glob("evaluation_*_task_attempts.json") if path.name.split("_")[1].isdigit()})
    rows = []
    for step in steps:
        attempted = succeeded = crashed = 0
        for run in runs:
            path = run_dir(run) / f"evaluation_{step}_task_attempts.json"
            if not path.exists():
                continue
            episodes = {}
            for attempt in json.loads(path.read_text()):
                episodes.setdefault(attempt["seed"], []).append(attempt)
            for tasks in episodes.values():
                tasks.sort(key=lambda a: a["task_index"])
                for before, after in zip(tasks, tasks[1:]):
                    if {kind(before), kind(after)} == {"LEFT", "RIGHT"}:
                        attempted += 1
                        succeeded += int(after["success"])
                        crashed += int(after["collision"])
        rows.append((step, attempted, succeeded, crashed))
    return rows


def finished(run):
    path = run_dir(run) / "run.json"
    return path.exists() and json.loads(path.read_text()).get("status") == "trained"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    result, skipped = {"groups": {}}, []
    for name, runs in GROUPS:
        if not all(finished(run) for run in runs):
            skipped.append(name)
            continue
        episodes, later, windows = training(runs)
        p = static_probability(runs[0])
        result["groups"][name] = {
            "runs": list(runs), "static_probability": p, "episodes": episodes, "task_attempts": episodes + later,
            "later_attempts": later, "first_task_share_per_500k": [first / (first + rest) for first, rest in windows],
            "crossing_share_estimate": crossing_share(p),
            "crossings_per_run_estimate": later * crossing_share(p) / len(runs),
            "monitoring_crossings": [{"step": s, "attempted": n, "succeeded": k, "crashed": c}
                                     for s, n, k, c in monitoring_crossings(runs)]}
    result["skipped_still_training"] = skipped
    result["six_task_lists"] = {"static_probability_0.2": list_shares(0.2), "static_probability_0": list_shares(0.0)}

    groups = result["groups"]
    lines = ["# Where six-task training practice starts", "",
             "Written by [`checks/practice_share.py`](../checks/practice_share.py). Read-only: from saved training "
             "and monitoring records; nothing is simulated and no test seeds are used.", "",
             "A task is drawn only after the previous one succeeds. So an episode's first task starts from the "
             "episode's start (ego 35 m behind its car; in B3's and B4's round 1, half the episodes begin from a "
             "practice start instead), and every later task starts where the task before it ended.", "",
             "## 1. Training task attempts by where they start", "",
             "| Runs | Episodes | Task attempts | First task of an episode | Later tasks (start where the last ended) "
             "| First-task share per 500k steps |", "|---|---:|---:|---:|---:|---|"]
    for name, g in groups.items():
        per_window = ", ".join(f"{100 * share:.0f}%" for share in g["first_task_share_per_500k"])
        lines.append(f"| {name} | {g['episodes']:,} | {g['task_attempts']:,} | "
                     f"{100 * g['episodes'] / g['task_attempts']:.0f}% | {100 * g['later_attempts'] / g['task_attempts']:.0f}% "
                     f"| {per_window} |")
    lines += ["", "## 2. Crossings in training (estimate)", "",
              "Training does not record which task came before a failure, so this is an estimate: later attempts "
              "times the share of task pairs that are a crossing, assuming LEFT and RIGHT finish as often as other "
              "tasks. With 20% STATIC draws a pair is a crossing with probability 2 × (0.8/6)² = 3.6%; without "
              "STATIC, 2 × (1/6)² = 5.6%.", "",
              "| Runs | Later attempts per run | Crossing share of pairs | Crossings per run (estimate) |",
              "|---|---:|---:|---:|"]
    for name, g in groups.items():
        lines.append(f"| {name} | {g['later_attempts'] / len(g['runs']):,.0f} | {100 * g['crossing_share_estimate']:.1f}% "
                     f"| {g['crossings_per_run_estimate']:,.0f} |")
    lines += ["", "## 3. Crossings at monitoring checkpoints", "",
              "Natural starts, monitoring episodes 10,000–10,099, deterministic actions, all runs of a group pooled: "
              "succeeded / attempted (crashed).", "", "| Runs | Checkpoints |", "|---|---|"]
    for name, g in groups.items():
        cells = "; ".join(f"{m['step'] / 1e6:.2f}M {m['succeeded']}/{m['attempted']} ({m['crashed']})"
                          for m in g["monitoring_crossings"]) or "–"
        lines.append(f"| {name} | {cells} |")
    lines += ["", "## 4. Six-task lists that hold the hard transitions (exact)", "",
              "Every one of the 7⁶ lists weighted by its probability; each draw is STATIC with the given probability, "
              "else one of the six dynamic tasks uniformly.", "",
              "| STATIC share | A crossing | BACK right after LEFT or RIGHT | Either | All six at most, if crossings always fail |",
              "|---:|---:|---:|---:|---:|"]
    for key, label in (("static_probability_0.2", "20%"), ("static_probability_0", "0%")):
        s = result["six_task_lists"][key]
        lines.append(f"| {label} | {100 * s['crossing']:.1f}% | {100 * s['back_after_side']:.1f}% | "
                     f"{100 * s['either']:.1f}% | {100 * (1 - s['crossing']):.1f}% |")
    if skipped:
        lines += ["", "Skipped, still training: " + ", ".join(skipped) + "."]
    (RESULTS / "practice_share.json").write_text(json.dumps(result, indent=1) + "\n")
    (RESULTS / "practice_share.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
