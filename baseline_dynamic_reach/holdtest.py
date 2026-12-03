"""Step 10c: score the hold-task arms on a fresh test set. Written and pre-registered on 2026-12-02, while the
10c runs were training and before any of them had finished (STEP10_PLAN.md section 4; EXPERIMENT_NOTES.md, Step 10c).

    python -B baseline_dynamic_reach/holdtest.py run       # once all 16 final models are trained
    python -B baseline_dynamic_reach/holdtest.py report    # results/step10/holdtest.md and holdtest.json

Policies, all on the hold task (the full task, hold 1.0 s, slot-first sampling: O3_c1w0t4_n256_h10's environment):
    scratch    O3_c1w0t4_n256_h10, seeds 7-28, final models   (the scratch pipeline's round 3)
    finetune   F3_c1w0t4_n256_h10, seeds 7-28, final models   (round 3 from the adopted reach policy)
    zero_shot  O3_c1w0t4_n256, seeds 7-28                     (the reach recipe, untrained on hold: where finetune starts)
    scripted   the scripted driver                             (the task's yardstick)

Episodes: seeds 80,000-80,499 (500 per model), searched before use and found nowhere in the code, notes or saved
results. They are used for this comparison only. Each run's saved environment must equal the hold task exactly.

The bar (STEP10_PLAN.md, written before the runs), finetune against scratch, paired by training seed:
    finetune wins   mean difference >= +0.10, p < 0.05, and finetune ahead on at least 6 of 8 seeds;
    finetune loses  mean difference <= -0.10, p < 0.05, and scratch ahead on at least 6 of 8 seeds;
    otherwise inconclusive.

Training curves (the plan's prediction 2, "finetune ahead early, level or behind by the end") come from the runs' own
training logs: success per 200,000-transition window of round 3, paired by seed. They use no test episodes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline_dynamic_reach.config import (ADOPTED, FINETUNE_ARM, MODELS_DIR, RESULTS_DIR, SLOTS, STEP10_SEEDS,
                                           arm_config, run_name)
from baseline_dynamic_reach.grid import paired
from baseline_dynamic_reach.rescore import describe, episode

SCRATCH_ARM = "O3_c1w0t4_n256_h10"
ARMS_SCORED = {"scratch": SCRATCH_ARM, "finetune": FINETUNE_ARM, "zero_shot": ADOPTED}
FIRST, EPISODES = 80_000, 500
OUTPUT_DIR = RESULTS_DIR / "step10" / "holdtest"
BAR = 0.10
WINDOW = 200_000
REACH_BASELINE = RESULTS_DIR / "step10" / "rescore.json"  # 10a: the reach recipe on the reach task, slot-first.


def hold_task():
    return arm_config(SCRATCH_ARM)["environment"]


def check_environment(models_dir, label, seed):
    """A trained 10c run must have been trained on exactly the hold task (the zero-shot reach runs are not)."""
    if label == "zero_shot":
        return
    sidecar = json.loads((models_dir / f"{run_name(ARMS_SCORED[label], seed)}.json").read_text(encoding="utf-8"))
    if sidecar.get("status") != "trained" or sidecar["environment"] != hold_task():
        raise ValueError(f"{run_name(ARMS_SCORED[label], seed)}: not a trained run on the hold task.")


def job(args):
    label, seed, models_dir, first, episodes, out = args
    import torch
    from stable_baselines3 import PPO
    from baseline_dynamic_reach.environment import ReachEnv
    torch.set_num_threads(1)
    if label == "scripted":
        policy, name = "scripted", "scripted"
    else:
        check_environment(models_dir, label, seed)
        name = run_name(ARMS_SCORED[label], seed)
        policy = PPO.load(models_dir / f"{name}.zip", device="cpu")
    env = ReachEnv(**hold_task())
    try:
        rows = [{"policy": label, "run": name, **episode(env, policy, episode_seed, False)}
                for episode_seed in range(first, first + episodes)]
    finally:
        env.close()
    folder = out / label
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return label, name, sum(row["outcome"] == "S" for row in rows)


def run_all(args):
    jobs = [(label, seed, args.models_dir, args.first, args.episodes, args.out)
            for label in ARMS_SCORED for seed in args.seeds] + [("scripted", None, args.models_dir, args.first,
                                                                 args.episodes, args.out)]
    for label, seed, *_ in jobs:  # Refuse before any episode is played, so the test set is never half-used.
        if seed is not None:
            check_environment(args.models_dir, label, seed)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for label, name, successes in pool.map(job, jobs):
            print(f"{label:>10} {name:>30}: {successes}/{args.episodes}", flush=True)


def load(out, label, name):
    with (out / label / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def held_on_arrival(rows):
    """Share of episodes won on the first entry into the box: the policy arrived and stayed."""
    return sum(row["outcome"] == "S" and row["entries"] == "1" for row in rows) / len(rows)


def verdict(test):
    if test["mean"] >= BAR and test["p"] < 0.05 and test["ahead"] >= 6:
        return "finetune wins"
    if test["mean"] <= -BAR and test["p"] < 0.05 and test["n"] - test["ahead"] >= 6:
        return "finetune loses"
    return "inconclusive"


def training_curve(results_dir, run):
    """Success rate of a run's training episodes per WINDOW transitions: [(window end, rate, episodes)]."""
    with (results_dir / run / "training_episodes.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    windows = {}
    for row in rows:
        windows.setdefault(int(row["timesteps"]) // WINDOW, []).append(int(row["success"]))
    # Only whole windows. A run stops a few hundred transitions past its budget (2,000,640 of 2M), and the episodes
    # that end in that scrap would otherwise form a last "window" of a handful of episodes (fixed 2026-12-02, after
    # the first report printed one; it is not part of the bar).
    last = max(int(row["timesteps"]) for row in rows)
    return [((index + 1) * WINDOW, statistics.fmean(values), len(values)) for index, values in sorted(windows.items())
            if (index + 1) * WINDOW <= last]


def crash_by_slot(rows):
    """Crash share per goal slot (prediction 5: FRONT still crashes most)."""
    return {slot: [sum(r["outcome"] == "C" for r in rows if r["slot"] == slot), sum(r["slot"] == slot for r in rows)]
            for slot in ("front", "back", "left", "right")}


def report(args):
    out, seeds = args.out, args.seeds
    result = {"first_seed": args.first, "episodes": args.episodes, "seeds": list(seeds), "environment": hold_task(),
              "policies": {}, "per_seed_success": {}}
    for label in ARMS_SCORED:
        names = [run_name(ARMS_SCORED[label], seed) for seed in seeds]
        rows = [row for name in names for row in load(out, label, name)]
        result["policies"][label] = {**describe(rows), "held_on_arrival": held_on_arrival(rows),
                                     "crash_by_slot": crash_by_slot(rows)}
        result["per_seed_success"][label] = [sum(r["outcome"] == "S" for r in load(out, label, name)) / args.episodes
                                             for name in names]
    scripted = load(out, "scripted", "scripted")
    result["policies"]["scripted"] = {**describe(scripted), "held_on_arrival": held_on_arrival(scripted),
                                      "crash_by_slot": crash_by_slot(scripted)}
    per_seed = result["per_seed_success"]
    test = paired([f - s for f, s in zip(per_seed["finetune"], per_seed["scratch"])])
    result["finetune_vs_scratch"] = {**test, "verdict": verdict(test)}
    result["finetune_vs_zero_shot"] = paired([f - z for f, z in zip(per_seed["finetune"], per_seed["zero_shot"])])
    result["scratch_vs_zero_shot"] = paired([s - z for s, z in zip(per_seed["scratch"], per_seed["zero_shot"])])
    # Prediction 2: round-3 training curves, paired by seed, window by window.
    curves = {label: {seed: training_curve(args.results_dir, run_name(ARMS_SCORED[label], seed)) for seed in seeds}
              for label in ("scratch", "finetune")}
    windows = min(len(curve) for label in curves for curve in curves[label].values())
    result["training_curves"] = [{
        "transitions": curves["scratch"][seeds[0]][index][0],
        "scratch": statistics.fmean(curves["scratch"][seed][index][1] for seed in seeds),
        "finetune": statistics.fmean(curves["finetune"][seed][index][1] for seed in seeds),
        "finetune_minus_scratch": paired([curves["finetune"][seed][index][1] - curves["scratch"][seed][index][1]
                                          for seed in seeds])} for index in range(windows)]
    # Earlier rounds of the scratch pipeline (their own practice task): did it learn anything before round 3?
    result["scratch_earlier_rounds_last_window"] = {
        arm: statistics.fmean(training_curve(args.results_dir, run_name(arm, seed))[-1][1] for seed in seeds)
        for arm in ("E1_n256_h10", "O2_c1w0t4_n256_h10")}
    if REACH_BASELINE.exists():  # Predictions 4 and 5 compare per-slot results with the reach task's (10a).
        reach = json.loads(REACH_BASELINE.read_text(encoding="utf-8"))["conditions"]["slot_first"]["ppo"]["by_slot"]
        result["reach_by_slot"] = reach
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (args.out.parent / "holdtest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    text = render(result)
    (args.out.parent / "holdtest.md").write_text(text, encoding="utf-8")
    print(text)


def pct(x):
    return f"{100 * x:.1f}%"


def render(result):
    p = result["policies"]
    lines = ["# Step 10c: hold 1.0 s, from scratch and fine-tuned", "",
             f"Final models, {len(result['seeds'])} training seeds x {result['episodes']} episodes (seeds "
             f"{result['first_seed']:,}-{result['first_seed'] + result['episodes'] - 1:,}, fresh), on the hold task "
             "(full task, hold 1.0 s, slot-first).", "",
             "| Policy | success | 95% CI | crash | timeout | held on arrival | FRONT | BACK | LEFT | RIGHT |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for label, entry in p.items():
        low, high = entry["success_ci95"]
        slots = " | ".join(f"{pct(k / n)}" if n else "-" for k, n in entry["by_slot"].values())
        lines.append(f"| {label} | {entry['successes']}/{entry['episodes']} ({pct(entry['success_rate'])}) | "
                     f"{pct(low)}-{pct(high)} | {pct(entry['crash_rate'])} | {pct(entry['timeout_rate'])} | "
                     f"{pct(entry['held_on_arrival'])} | {slots} |")
    test = result["finetune_vs_scratch"]
    lines += ["", f"**Finetune vs scratch (the bar):** {100 * test['mean']:+.1f} pts, 95% CI {100 * test['ci95'][0]:+.1f} to "
              f"{100 * test['ci95'][1]:+.1f}, p {test['p']:.2g}, finetune ahead on {test['ahead']}/{test['n']} seeds: "
              f"**{test['verdict']}**.", "",
              "Per seed (success): " + "; ".join(
                  f"{seed}: scratch {pct(s)}, finetune {pct(f)}" for seed, s, f in zip(
                      result["seeds"], result["per_seed_success"]["scratch"], result["per_seed_success"]["finetune"])), "",
              "## How episodes end", "",
              "| Policy | entered the box | median speed over the anchor at first entry (m/s) | entries > 5 m/s faster | "
              "median longest stay (decisions) | first exit: overshoot / fell back / sideways |", "|---|---|---|---|---|---|"]
    for label, entry in p.items():
        exits = entry["first_exits"]
        speed = entry["entry_relative_speed_median"]
        lines.append(f"| {label} | {pct(entry['entered_share'])} | {'-' if speed is None else f'{speed:+.1f}'} | "
                     f"{'-' if speed is None else pct(entry['entry_relative_speed_share_above_5'])} | "
                     f"{entry['longest_stay_median_entered']} | {exits['overshoot']} / {exits['fell_back']} / "
                     f"{exits['sideways']} |")
    lines += ["", f"## Round-3 training curves (training episodes, mean of {len(result['seeds'])} seeds)", "",
              "| transitions | scratch | finetune | finetune - scratch (paired) |", "|---|---|---|---|"]
    for window in result["training_curves"]:
        diff = window["finetune_minus_scratch"]
        lines.append(f"| {window['transitions']:,} | {pct(window['scratch'])} | {pct(window['finetune'])} | "
                     f"{100 * diff['mean']:+.1f} pts, p {diff['p']:.2g}, ahead {diff['ahead']}/{diff['n']} |")
    lines += ["", "Scratch pipeline, last 200k of the earlier rounds (their own practice task): " + ", ".join(
        f"{arm} {pct(rate)}" for arm, rate in result["scratch_earlier_rounds_last_window"].items()) + ".", ""]
    # Predictions 4 and 5. The reach row is 10a's re-score (the adopted recipe on the reach task, slot-first, the 8f
    # test seeds 60,000-60,499): other episodes, so it describes the per-slot pattern; it is not a paired test.
    slots = ("front", "back", "left", "right")
    lines += ["## By slot: success (crash) on the hold task, against the reach task (predictions 4 and 5)", "",
              "| Policy | " + " | ".join(s.upper() for s in slots) + " |", "|---|" + "---|" * len(slots)]
    for label, entry in p.items():
        lines.append(f"| {label} | " + " | ".join(
            f"{pct(entry['by_slot'][s][0] / entry['by_slot'][s][1])} ({pct(entry['crash_by_slot'][s][0] / entry['crash_by_slot'][s][1])})"
            for s in slots) + " |")
    reach = result.get("reach_by_slot")
    if reach:
        lines.append("| reach task, adopted recipe (10a) | " + " | ".join(pct(reach[s][0] / reach[s][1]) for s in slots) + " |")
        for label in ("scratch", "finetune"):
            by = p[label]["by_slot"]
            lines.append(f"| {label} minus reach task | " + " | ".join(
                f"{100 * (by[s][0] / by[s][1] - reach[s][0] / reach[s][1]):+.1f} pts" for s in slots) + " |")
    lines += ["", "## Failure modes (counts over all episodes)", ""]
    for label, entry in p.items():
        lines.append(f"- **{label}:** " + (", ".join(f"{mode} {count}" for mode, count in entry["failure_modes"].items())
                                           or "none"))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("--workers", type=int, default=25)
    # Defaults are the pre-registered test. The options exist only to test this script on smoke models and other seeds.
    parser.add_argument("--seeds", type=int, nargs="+", default=list(STEP10_SEEDS))
    parser.add_argument("--first", type=int, default=FIRST)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.first == FIRST and args.out != OUTPUT_DIR:
        parser.error("The test seeds are used once, for the pre-registered output only.")
    run_all(args) if args.action == "run" else report(args)


if __name__ == "__main__":
    main()
