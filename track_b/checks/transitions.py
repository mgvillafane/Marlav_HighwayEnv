"""Success per task-to-task transition, from a stage's saved test records. Read-only.

    python -B track_b/checks/transitions.py --stage b4

A task is drawn only after the previous one succeeds, so each task starts where the previous one ended. For every
(stage, arm) tested on the stage's fresh range and every training seed, this counts the attempts, successes and
crashes of each task by the task finished just before it ("start" for the first task: ego 35 m behind its car).
Writes track_b/results/<stage>/transitions.json and transitions.md: the mechanism measures per seed (crossing
LEFT<->RIGHT, BACK after LEFT, BACK after RIGHT) and the key transitions pooled over seeds.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from track_b.stages import RESULTS, STAGES, label, run_dir, run_name, test_runs

KEY = [("start", t) for t in ("FRONT", "BACK", "LEFT", "RIGHT", "PASS", "STATIC")] + [
    ("LEFT", "RIGHT"), ("RIGHT", "LEFT"), ("LEFT", "BACK"), ("RIGHT", "BACK"), ("LEFT", "FRONT"), ("RIGHT", "FRONT"),
    ("FRONT", "BACK"), ("PASS", "BACK"), ("STATIC", "BACK"), ("BACK", "FRONT"), ("FRONT", "LEFT"), ("FRONT", "RIGHT")]


def kind(attempt):
    if attempt.get("goal_type") == "static":
        return "STATIC"
    return "PASS" if attempt["slot"].startswith("pass_") else attempt["slot"].upper()


def counts(path):
    """{(previous, next): [attempts, successes, crashes]} for one run's test."""
    table = defaultdict(lambda: [0, 0, 0])
    episodes = defaultdict(list)
    for attempt in json.loads(path.read_text()):
        episodes[attempt["seed"]].append(attempt)
    for attempts in episodes.values():
        attempts.sort(key=lambda a: a["task_index"])
        for i, attempt in enumerate(attempts):
            cell = table[("start" if i == 0 else kind(attempts[i - 1]), kind(attempt))]
            cell[0] += 1
            cell[1] += int(attempt["success"])
            cell[2] += int(attempt["collision"])
    return table


def rate(cells, pairs, column=1):
    n = sum(cells.get(p, [0, 0, 0])[0] for p in pairs)
    k = sum(cells.get(p, [0, 0, 0])[column] for p in pairs)
    return (100 * k / n if n else None), n


def show(value):
    percent, n = value
    return f"– (0)" if percent is None else f"{percent:.0f}% ({n})"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    first = STAGES[args.stage]["test"]["first_seed"]
    result, lines = {}, [f"# Transitions on {first:,}–{first + STAGES[args.stage]['test']['episodes'] - 1:,}", "",
                         "Written by `track_b/checks/transitions.py`. Success (attempts) of a task by the task "
                         "finished just before it; \"start\" is the first task, from 35 m behind the car.", "",
                         "## Mechanism measures, per training seed", "",
                         "| Policy | Seed | Crossing LEFT↔RIGHT | BACK after LEFT | BACK after RIGHT |",
                         "|---|---:|---|---|---|"]
    pooled_by_policy = {}
    for stage, arm in test_runs(args.stage):
        name = label(args.stage, (stage, arm))
        pooled = defaultdict(lambda: [0, 0, 0])
        result[name] = {}
        for seed in STAGES[stage]["seeds"]:
            path = run_dir(run_name(stage, arm, seed)) / f"test_{first}_task_attempts.json"
            if not path.exists():
                sys.exit(f"{path} is missing: run track_b/test.py --stage {args.stage} first.")
            cells = counts(path)
            for key, (n, s, c) in cells.items():
                pooled[key][0] += n
                pooled[key][1] += s
                pooled[key][2] += c
            result[name][seed] = {f"{a}->{b}": v for (a, b), v in sorted(cells.items())}
            lines.append(f"| {name} | {seed} | {show(rate(cells, [('LEFT', 'RIGHT'), ('RIGHT', 'LEFT')]))} | "
                         f"{show(rate(cells, [('LEFT', 'BACK')]))} | {show(rate(cells, [('RIGHT', 'BACK')]))} |")
        pooled_by_policy[name] = pooled
        result[name]["pooled"] = {f"{a}->{b}": v for (a, b), v in sorted(pooled.items())}
    names = list(pooled_by_policy)
    lines += ["", "## Key transitions, seeds pooled: success, crash (attempts)", "",
              "| Previous → next | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for pair in KEY:
        cells = []
        for name in names:
            success, n = rate(pooled_by_policy[name], [pair])
            crash, _ = rate(pooled_by_policy[name], [pair], column=2)
            cells.append("–" if success is None else f"{success:.0f}%, {crash:.0f}% ({n})")
        lines.append(f"| {pair[0]} → {pair[1]} | " + " | ".join(cells) + " |")
    out = RESULTS / args.stage
    (out / "transitions.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "transitions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
