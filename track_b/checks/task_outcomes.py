"""Where a Track B stage's final models fail on its test set: per task, and BACK by the task before it.

    python -B track_b/checks/task_outcomes.py --stage b2 [--out track_b/results/b2/task_outcomes.json]

Reads only the test files written by track_b/test.py (test_<first seed>_task_attempts.json); runs nothing.
Prints, for each tested (stage, arm), pooled over its 5 seeds:
  1. per task, the share of attempts that succeed, crash, time out or break the route, and the mean seconds of
     the successful ones;
  2. how each episode that did not complete all six ended (failing task x cause), as a share of all episodes;
  3. BACK attempts split by the task before them (the first task of an episode has none), per seed group.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from track_b.stages import STAGES, label, run_dir, run_name, test_runs

TASKS = ("front", "back", "left", "right", "pass_left", "pass_right", "static")
CAUSES = ("collision", "timeout", "route_violation")


def task(attempt):
    return "static" if attempt["goal_type"] == "static" else attempt["slot"]


def attempts(name, first_seed):
    return json.loads((run_dir(name) / f"test_{first_seed}_task_attempts.json").read_text())


def per_task(rows):
    out = {}
    for t in TASKS:
        xs = [a for a in rows if task(a) == t]
        if not xs:
            continue
        seconds = [a["task_seconds"] for a in xs if a["success"]]
        out[t] = {"attempts": len(xs), "success": sum(a["success"] for a in xs) / len(xs),
                  **{c: sum(bool(a[c]) for a in xs) / len(xs) for c in CAUSES},
                  "mean_seconds_when_successful": statistics.fmean(seconds) if seconds else None}
    return out


def back_by_previous(runs):
    counts = defaultdict(lambda: {"attempts": 0, "success": 0, "collision": 0, "timeout": 0})
    for rows in runs:
        for i, a in enumerate(rows):
            if task(a) != "back":
                continue
            previous = task(rows[i - 1]) if a["task_index"] > 0 else "(first task)"
            c = counts[previous]
            c["attempts"] += 1
            for k in ("success", "collision", "timeout"):
                c[k] += bool(a[k])
    return {p: {"attempts": c["attempts"], **{k: c[k] / c["attempts"] for k in ("success", "collision", "timeout")}}
            for p, c in sorted(counts.items(), key=lambda kv: -kv[1]["attempts"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    spec = STAGES[args.stage]
    first_seed = spec["test"]["first_seed"]
    result = {}
    for key in test_runs(args.stage):
        seeds = STAGES[key[0]]["seeds"]
        by_seed = {s: attempts(run_name(*key, s), first_seed) for s in seeds}
        pooled = [a for rows in by_seed.values() for a in rows]
        episodes = sum(len({a["seed"] for a in rows}) for rows in by_seed.values())
        endings = defaultdict(int)
        for a in pooled:
            if not a["success"]:
                cause = next((c for c in CAUSES if a[c]), "other")
                endings[f"{task(a)}: {cause}"] += 1
        back_success = {s: per_task(rows).get("back", {}).get("success") for s, rows in by_seed.items()}
        result[label(args.stage, key)] = {
            "per_task": per_task(pooled),
            "per_seed_back_success": back_success,
            "episode_endings": {k: v / episodes for k, v in sorted(endings.items(), key=lambda kv: -kv[1])},
            "back_by_previous_task": back_by_previous(by_seed.values()),
        }
        # BACK by previous task, separately for seeds that do and do not learn BACK (above / below 50%).
        for group, chosen in (("seeds with BACK >= 50%", [s for s, v in back_success.items() if v and v >= 0.5]),
                              ("seeds with BACK < 50%", [s for s, v in back_success.items() if not v or v < 0.5])):
            if chosen:
                result[label(args.stage, key)][f"back_by_previous_task, {group} {chosen}"] = \
                    back_by_previous([by_seed[s] for s in chosen])
    for name, r in result.items():
        print(f"\n## {name}\nPer attempt: success / collision / timeout / route (attempts), mean seconds when successful")
        for t, v in r["per_task"].items():
            print(f"  {t:10s} {v['success']:5.0%} {v['collision']:5.0%} {v['timeout']:5.0%} "
                  f"{v['route_violation']:5.0%} ({v['attempts']:4d})  {v['mean_seconds_when_successful'] or 0:4.1f} s")
        print("Episodes ending, share of all: " + ", ".join(f"{k} {v:.1%}" for k, v in
                                                          list(r["episode_endings"].items())[:6]))
        for k, v in r.items():
            if k.startswith("back_by_previous_task"):
                print(f"BACK by previous task ({k[len('back_by_previous_task'):].strip(', ') or 'all seeds'}):")
                for p, c in v.items():
                    print(f"  after {p:13s} {c['attempts']:4d} attempts: success {c['success']:4.0%}, "
                          f"collision {c['collision']:4.0%}, timeout {c['timeout']:4.0%}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
