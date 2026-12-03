"""Steps 10a and 10b: re-score the adopted recipe's 8 checkpoints under changed goal settings. No training.

    python -B baseline_dynamic_reach/rescore.py run        # every condition, in parallel (about 15 min on the PC)
    python -B baseline_dynamic_reach/rescore.py report     # results/step10/rescore.md and rescore.json

The 8 final models of O3_c1w0t4_n256 (seeds 7-28) and the scripted driver, on the 500 episodes of the Step 8f test
(seeds 60,000-60,499). Reusing that set is deliberate: no policy is selected here, and the control condition must
reproduce 8f's saved episodes exactly, which proves the loop below measures what evaluate.py measured.

Conditions (each is the control with one goal setting changed; the policy never changes):
    control      anchor_first sampling, hold 0.1 s       must reproduce 3,580 / 4,000 (89.5%) episode by episode
    slot_first   10a: slot-first sampling, hold 0.1 s    the re-baseline for Step 10c
    hold05/10/20 10b: hold 0.5 / 1.0 / 2.0 s
    hold10_g03   10b: hold 1.0 s with a 0.3 s exit grace (the inherited hold_grace_seconds)
    hold10_mask  10b diagnostic: hold 1.0 s, with the hold_progress input shown to the policy as 0 throughout.
                 The policy has only ever seen hold_progress = 0 (at a 0.1 s hold it is 0 until the episode ends),
                 so any value above 0 is new to it; this separates "it cannot hold" from "the new input confuses it".

Per episode, beyond the outcome: when ego first enters the slot box and at what speed relative to the anchor, how
many decisions in a row it stays inside, and, when it leaves, which way: past the slot (overshoot), behind it
(fell back) or sideways. Crashes are split into before reaching the box, inside it, and after leaving it.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import json
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from baseline_dynamic_reach.config import MODELS_DIR, RESULTS_DIR, SLOTS, STEP8_CONFIRM_SEEDS, STEP8_SCREEN_SEEDS
from baseline_dynamic_reach.evaluate import wilson

RECIPE = "O3_c1w0t4_n256"
SEEDS = STEP8_SCREEN_SEEDS + STEP8_CONFIRM_SEEDS  # 7, 10, ..., 28
FIRST, EPISODES = 60_000, 500
SAVED = "eval8/s60000_final/evaluation_episodes.csv"
OUTPUT_DIR = RESULTS_DIR / "step10" / "rescore"
CONDITIONS = {
    "control": {},
    "slot_first": {"goal_sampling": "slot_first"},
    "hold05": {"hold_seconds": 0.5},
    "hold10": {"hold_seconds": 1.0},
    "hold20": {"hold_seconds": 2.0},
    "hold10_g03": {"hold_seconds": 1.0, "hold_grace_seconds": 0.3},
    "hold10_mask": {"hold_seconds": 1.0, "mask_hold_progress": True},
}
LETTER = {"success": "S", "collision": "C", "timeout": "T", "anchor_lost": "L"}


def environment(condition):
    sidecar = json.loads((MODELS_DIR / f"{RECIPE}_seed{SEEDS[0]}.json").read_text(encoding="utf-8"))
    env = deepcopy(sidecar["environment"])
    env["goal_config"].update({k: v for k, v in CONDITIONS[condition].items() if k != "mask_hold_progress"})
    return env


def episode(env, policy, seed, mask):
    from baseline_dynamic_waypoint.scripted import scripted_action
    obs, start = env.reset(seed=seed)
    ego = env.highway.vehicle
    radius, tolerance = env.goal_config["radius"], env.goal_config["lateral_tolerance"]
    row = {"seed": seed, "slot": start["slot"], "initial_distance": start["distance_to_goal"],
           "lane_changes_required": abs(start["goal_lane"] - ego.lane_index[2]), "goal_resets": start.get("goal_resets", 1),
           "entries": 0, "first_entry_seconds": "", "entry_speed": "", "entry_relative_speed": "",
           "longest_stay_decisions": 0, "first_exit": "", "exits_overshoot": 0, "exits_fell_back": 0, "exits_sideways": 0}
    total, length, inside_before, stay = 0.0, 0, False, 0
    terminated = truncated = False
    while not (terminated or truncated):
        if policy == "scripted":
            action = scripted_action(env)
        else:
            seen = {**obs, "hold_progress": np.zeros_like(obs["hold_progress"])} if mask else obs
            action = int(policy.predict(seen, deterministic=True)[0])
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        length += 1
        crashed, lost = info["is_collision"], info["is_anchor_lost"]
        inside = not (crashed or lost) and env.in_slot()
        if inside and not inside_before:
            row["entries"] += 1
            if row["entries"] == 1:
                row.update(first_entry_seconds=length / env.env_config["policy_frequency"], entry_speed=float(ego.speed),
                           entry_relative_speed=float(ego.speed - env.anchor.speed))
        stay = stay + 1 if inside else 0
        row["longest_stay_decisions"] = max(row["longest_stay_decisions"], stay)
        if inside_before and not inside and not (crashed or lost):
            along, across = env.slot_error()  # Slot minus ego: negative along means ego is past the slot.
            kind = ("overshoot" if along <= -radius else "fell_back" if along >= radius
                    else "sideways" if abs(across) >= tolerance else "overshoot" if along < 0 else "fell_back")
            row[f"exits_{kind}"] += 1
            row["first_exit"] = row["first_exit"] or kind
        if crashed:
            row["crash_where"] = "in box" if inside_before else "after leaving" if row["entries"] else "before reaching"
        inside_before = inside
    outcome = next(name for name in LETTER if info[f"is_{name}"])
    if outcome == "success":
        mode = "success"
    elif outcome == "collision":
        mode = "crash " + row["crash_where"]
    else:
        mode = "never reached" if not row["entries"] else f"left the box ({row['first_exit'] or 'still inside'})"
    row.pop("crash_where", None)
    row.update(outcome=LETTER[outcome], failure_mode=mode, reward=total, length=length)
    return row


def job(args):
    condition, run = args
    import torch
    from stable_baselines3 import PPO
    from baseline_dynamic_reach.environment import ReachEnv
    torch.set_num_threads(1)
    policy = "scripted" if run == "scripted" else PPO.load(MODELS_DIR / f"{run}.zip", device="cpu")
    env = ReachEnv(**environment(condition))
    try:
        rows = [{"condition": condition, "policy": run, **episode(env, policy, seed, CONDITIONS[condition].get(
            "mask_hold_progress", False))} for seed in range(FIRST, FIRST + EPISODES)]
    finally:
        env.close()
    out = OUTPUT_DIR / condition
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{run}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return condition, run, sum(row["outcome"] == "S" for row in rows)


def run_all(conditions, workers):
    runs = [f"{RECIPE}_seed{seed}" for seed in SEEDS]
    jobs = [(c, r) for c in conditions for r in runs] + [(c, "scripted") for c in conditions if c != "hold10_mask"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for condition, run, successes in pool.map(job, jobs):
            print(f"{condition:>12} {run:>24}: {successes}/{EPISODES}", flush=True)


def load(condition, run):
    path = OUTPUT_DIR / condition / f"{run}.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_control():
    """The control must be 8f's saved evaluation, episode by episode: outcome, length and return."""
    for seed in SEEDS:
        run = f"{RECIPE}_seed{seed}"
        with (RESULTS_DIR / run / SAVED).open(newline="", encoding="utf-8") as handle:
            saved = [row for row in csv.DictReader(handle) if row["policy"] == "ppo"]
        mine = load("control", run)
        for old, new in zip(saved, mine, strict=True):
            letter = next(LETTER[name] for name in LETTER if old[name] == "1")
            if (int(old["seed"]), letter, old["length"], old["reward"]) != (int(new["seed"]), new["outcome"],
                                                                         new["length"], new["reward"]):
                raise AssertionError(f"{run} seed {old['seed']}: saved {letter}/{old['length']}/{old['reward']}, "
                                     f"re-scored {new['outcome']}/{new['length']}/{new['reward']}")
    return True


def paired(differences):
    from baseline_dynamic_reach.grid import paired as grid_paired
    return grid_paired(differences)


def describe(rows):
    n = len(rows)
    k = sum(row["outcome"] == "S" for row in rows)
    entered = [row for row in rows if row["entries"] != "0"]
    speeds = [float(row["entry_relative_speed"]) for row in entered]
    failures = [row for row in rows if row["outcome"] != "S"]
    modes = {}
    for row in failures:
        modes[row["failure_mode"]] = modes.get(row["failure_mode"], 0) + 1
    return {
        "episodes": n, "successes": k, "success_rate": k / n, "success_ci95": wilson(k, n),
        "crash_rate": sum(row["outcome"] == "C" for row in rows) / n,
        "timeout_rate": sum(row["outcome"] == "T" for row in rows) / n,
        "by_slot": {slot: [sum(r["outcome"] == "S" for r in rows if r["slot"] == slot),
                           sum(r["slot"] == slot for r in rows)] for slot in SLOTS},
        "entered_share": len(entered) / n,
        "entry_relative_speed_median": statistics.median(speeds) if speeds else None,
        "entry_relative_speed_share_above_5": sum(s > 5 for s in speeds) / len(speeds) if speeds else None,
        "longest_stay_median_entered": statistics.median(int(r["longest_stay_decisions"]) for r in entered) if entered else None,
        "failure_modes": dict(sorted(modes.items(), key=lambda item: -item[1])),
        "first_exits": {kind: sum(r["first_exit"] == kind for r in rows) for kind in ("overshoot", "fell_back", "sideways")},
    }


def report():
    check_control()
    runs = [f"{RECIPE}_seed{seed}" for seed in SEEDS]
    present = [c for c in CONDITIONS if all((OUTPUT_DIR / c / f"{r}.csv").exists() for r in runs)]
    result = {"recipe": RECIPE, "seeds": list(SEEDS), "first_seed": FIRST, "episodes": EPISODES,
              "control_reproduces_8f": True, "conditions": {}}
    per_seed = {}
    for condition in present:
        ppo = [row for run in runs for row in load(condition, run)]
        per_seed[condition] = [sum(r["outcome"] == "S" for r in load(condition, run)) / EPISODES for run in runs]
        entry = {"ppo": describe(ppo), "per_seed_success": per_seed[condition]}
        if (OUTPUT_DIR / condition / "scripted.csv").exists():
            entry["scripted"] = describe(load(condition, "scripted"))
        if condition != "control":
            entry["paired_vs_control"] = paired([a - b for a, b in zip(per_seed[condition], per_seed["control"])])
        result["conditions"][condition] = entry
    # 10a: how much of the change is only the new slot mix? Weight the control's per-slot rates by slot_first's mix.
    if "slot_first" in result["conditions"]:
        control, new = result["conditions"]["control"]["ppo"], result["conditions"]["slot_first"]["ppo"]
        mix = {slot: new["by_slot"][slot][1] / new["episodes"] for slot in SLOTS}
        result["slot_first_expected_from_mix"] = sum(mix[s] * control["by_slot"][s][0] / control["by_slot"][s][1] for s in SLOTS)
    (OUTPUT_DIR.parent / "rescore.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    text = render(result)
    (OUTPUT_DIR.parent / "rescore.md").write_text(text, encoding="utf-8")
    print(text)


def pct(x):
    return f"{100 * x:.1f}%"


def render(result):
    c = result["conditions"]
    lines = [f"# Steps 10a/10b: the adopted recipe re-scored, no training",
             "", f"{RECIPE}, 8 seeds x {EPISODES} episodes (seeds {FIRST:,}-{FIRST + EPISODES - 1:,}, the 8f test set). "
             "The control reproduces 8f's saved evaluation episode by episode (outcome, length and return).", "",
             "| Condition | PPO success (8 x 500) | vs control (paired by seed) | crash | timeout | scripted success | "
             "FRONT | BACK | LEFT | RIGHT |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, entry in c.items():
        ppo = entry["ppo"]
        low, high = ppo["success_ci95"]
        vs = entry.get("paired_vs_control")
        vs_text = "" if vs is None else (f"{100 * vs['mean']:+.1f} pts, p {vs['p']:.2g}, ahead {vs['ahead']}/8")
        scripted = entry.get("scripted")
        slots = " | ".join(f"{pct(k / n)} ({n})" for k, n in ppo["by_slot"].values())
        lines.append(f"| {name} | {ppo['successes']} ({pct(ppo['success_rate'])}, {pct(low)}-{pct(high)}) | {vs_text} | "
                     f"{pct(ppo['crash_rate'])} | {pct(ppo['timeout_rate'])} | "
                     f"{pct(scripted['success_rate']) if scripted else '-'} | {slots} |")
    if "slot_first_expected_from_mix" in result:
        lines += ["", f"10a: the control's per-slot rates, weighted by slot_first's slot mix, predict "
                  f"{pct(result['slot_first_expected_from_mix'])}; slot_first measures "
                  f"{pct(c['slot_first']['ppo']['success_rate'])}."]
    lines += ["", "## How episodes end (PPO, all 8 seeds)", "",
              "| Condition | entered the box | median speed over the anchor at first entry (m/s) | entries > 5 m/s faster | "
              "median longest stay (decisions) | first exit: overshoot / fell back / sideways |", "|---|---|---|---|---|---|"]
    for name, entry in c.items():
        ppo = entry["ppo"]
        exits = ppo["first_exits"]
        lines.append(f"| {name} | {pct(ppo['entered_share'])} | {ppo['entry_relative_speed_median']:+.1f} | "
                     f"{pct(ppo['entry_relative_speed_share_above_5'])} | {ppo['longest_stay_median_entered']} | "
                     f"{exits['overshoot']} / {exits['fell_back']} / {exits['sideways']} |")
    lines += ["", "## Failure modes (PPO, all 8 seeds; counts of 4,000)", ""]
    for name, entry in c.items():
        modes = ", ".join(f"{mode} {count}" for mode, count in entry["ppo"]["failure_modes"].items())
        lines.append(f"- **{name}:** {modes or 'none'}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    if args.action == "run":
        run_all(args.conditions, args.workers)
    else:
        report()


if __name__ == "__main__":
    main()
