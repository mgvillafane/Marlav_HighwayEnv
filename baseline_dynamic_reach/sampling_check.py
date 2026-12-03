"""Step 10a: what each goal sampler draws, before any policy sees it.

    python -B baseline_dynamic_reach/sampling_check.py

Both samplers on the same 2,000 traffic seeds (10,000-11,999; a reset only, no policy, so no test set is spent),
with the adopted recipe's task. Reports, per sampler:
- the slot marginal with 95% intervals, and a chi-square test against 25% each;
- the slot x anchor-lane table (slot_first must fill all 10 legal pairs);
- the traffic redraw rate (slot_first only: a drawn slot no car in range could host);
- per slot, the median initial distance and the lane changes needed (EXPERIMENT_NOTES.md section 3's table);
- how often the inherited 12 m/s lead car is the anchor, and how often a BACK/LEFT/RIGHT goal is blocked.
The tool checks itself first: anchor_first on seeds 10,000-10,199 must give section 3's counts (62/61/40/37).
Writes results/step10/sampling_check.md, sampling_check.json and sampling_episodes.csv.
"""
from collections import Counter
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline_dynamic_reach.blocked import tag
from baseline_dynamic_reach.config import RESULTS_DIR, SLOTS, arm_config
from baseline_dynamic_reach.environment import TARGET_SLOTS, ReachEnv
from baseline_dynamic_reach.evaluate import wilson

ADOPTED = "O3_c1w0t4_n256"
FIRST_SEED, EPISODES = 10_000, 2_000
SAMPLERS = ("anchor_first", "slot_first")
SECTION3_COUNTS = {"front": 62, "back": 61, "left": 40, "right": 37}  # Seeds 10,000-10,199, anchor_first.
OUTPUT_DIR = RESULTS_DIR / "step10"


def chi2_sf_df3(x):
    """P(X > x) for a chi-square variable with 3 degrees of freedom (closed form)."""
    return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


def environment(sampler):
    env = deepcopy(arm_config(ADOPTED)["environment"])
    env["goal_config"]["goal_sampling"] = sampler
    return env


def draw(sampler, first=FIRST_SEED, episodes=EPISODES):
    env = ReachEnv(**environment(sampler))
    rows = []
    try:
        for seed in range(first, first + episodes):
            _, info = env.reset(seed=seed)
            rows.append({"sampler": sampler, "seed": seed, "slot": env.slot,
                         "anchor_lane": int(env.anchor.lane_index[2]), "goal_resets": info.get("goal_resets", 1),
                         "initial_distance": float(info["distance_to_goal"]), **tag(env)})
    finally:
        env.close()
    return rows


def summarize(rows, lanes):
    n = len(rows)
    counts = Counter(row["slot"] for row in rows)
    chi2 = sum((counts[slot] - n / 4) ** 2 / (n / 4) for slot in SLOTS)
    pairs = Counter((row["slot"], row["anchor_lane"]) for row in rows)
    redrawn = [row for row in rows if row["goal_resets"] > 1]
    blr = [row for row in rows if row["slot"] in TARGET_SLOTS]
    return {
        "episodes": n,
        "slots": {slot: {"count": counts[slot], "share": counts[slot] / n, "ci95": wilson(counts[slot], n)}
                  for slot in SLOTS},
        "chi2_uniform": chi2, "chi2_p": chi2_sf_df3(chi2),
        "slot_by_anchor_lane": {slot: [pairs[(slot, lane)] for lane in range(lanes)] for slot in SLOTS},
        "legal_pairs_filled": sum(1 for (slot, lane), k in pairs.items() if k),
        "redraw_share": len(redrawn) / n,
        "redraws_by_slot": {slot: sum(row["slot"] == slot for row in redrawn) for slot in SLOTS},
        "max_goal_resets": max(row["goal_resets"] for row in rows),
        "median_distance": {slot: statistics.median(r["initial_distance"] for r in rows if r["slot"] == slot)
                            for slot in SLOTS},
        "lane_changes": {slot: [sum(r["slot"] == slot and r["lane_changes_required"] == k for r in rows)
                                for k in range(lanes)] for slot in SLOTS},
        "lead_car_anchor_share": sum(row["lead_car_anchor"] for row in rows) / n,
        "lead_car_anchor_by_slot": {slot: sum(r["lead_car_anchor"] for r in rows if r["slot"] == slot) for slot in SLOTS},
        "blocked_share_of_blr": sum(row["blocked"] for row in blr) / len(blr),
    }


def report(summaries, same_goal_share, lanes):
    a, s = summaries["anchor_first"], summaries["slot_first"]
    lines = [f"# Step 10a: the goal samplers on {EPISODES:,} traffic seeds ({FIRST_SEED:,}-{FIRST_SEED + EPISODES - 1:,})", "",
             "Resets only, no policy. Task: the adopted recipe's (full task). Both samplers see the same traffic seed, "
             "so differences are the sampler's.", "",
             "## Slot marginal", "",
             "| Slot | anchor_first | slot_first |", "|---|---|---|"]
    for slot in SLOTS:
        cells = []
        for summary in (a, s):
            info = summary["slots"][slot]
            low, high = info["ci95"]
            cells.append(f"{info['count']} ({100 * info['share']:.1f}%, 95% {100 * low:.1f}-{100 * high:.1f})")
        lines.append(f"| {slot.upper()} | {cells[0]} | {cells[1]} |")
    lines += [f"| chi-square vs 25% each (df 3) | {a['chi2_uniform']:.1f}, p {a['chi2_p']:.2g} | "
              f"{s['chi2_uniform']:.2f}, p {s['chi2_p']:.2f} |", "",
              "## Slot x anchor lane", "",
              "| Slot | " + " | ".join(f"anchor_first lane {k}" for k in range(lanes)) + " | "
              + " | ".join(f"slot_first lane {k}" for k in range(lanes)) + " |",
              "|---|" + "---:|" * (2 * lanes)]
    for slot in SLOTS:
        lines.append(f"| {slot.upper()} | " + " | ".join(map(str, a["slot_by_anchor_lane"][slot])) + " | "
                     + " | ".join(map(str, s["slot_by_anchor_lane"][slot])) + " |")
    lines += ["", f"Legal (slot, anchor lane) pairs occupied: anchor_first {a['legal_pairs_filled']} of 10, "
              f"slot_first {s['legal_pairs_filled']} of 10.", "",
              "## Traffic redraws (slot_first)", "",
              f"{100 * s['redraw_share']:.1f}% of episodes needed more than one traffic draw (most draws in one episode: "
              f"{s['max_goal_resets']}). By slot: " + ", ".join(f"{k.upper()} {v}" for k, v in s["redraws_by_slot"].items())
              + ". anchor_first never redraws.", "",
              "## Distance and lane changes", "",
              "| Slot | median distance, anchor_first (m) | slot_first (m) | lane changes 0/1/2, anchor_first | slot_first |",
              "|---|---:|---:|---|---|"]
    for slot in SLOTS:
        lines.append(f"| {slot.upper()} | {a['median_distance'][slot]:.0f} | {s['median_distance'][slot]:.0f} | "
                     + "/".join(map(str, a["lane_changes"][slot])) + " | " + "/".join(map(str, s["lane_changes"][slot])) + " |")
    lines += ["", "## Episode mix", "",
              f"- The inherited lead car is the anchor in {100 * a['lead_car_anchor_share']:.1f}% of anchor_first episodes "
              f"and {100 * s['lead_car_anchor_share']:.1f}% of slot_first episodes (by slot, slot_first: "
              + ", ".join(f"{k.upper()} {v}" for k, v in s["lead_car_anchor_by_slot"].items()) + ").",
              f"- BACK/LEFT/RIGHT goals blocked at reset: {100 * a['blocked_share_of_blr']:.1f}% (anchor_first), "
              f"{100 * s['blocked_share_of_blr']:.1f}% (slot_first).",
              f"- The two samplers draw the same goal (slot and anchor) in {100 * same_goal_share:.1f}% of seeds.", ""]
    return "\n".join(lines)


def main():
    # Self-check against the published section 3 counts before anything else.
    first200 = Counter(row["slot"] for row in draw("anchor_first", FIRST_SEED, 200))
    if dict(first200) != SECTION3_COUNTS:
        raise AssertionError(f"anchor_first on seeds 10,000-10,199 gives {dict(first200)}, notes say {SECTION3_COUNTS}")
    rows = {sampler: draw(sampler) for sampler in SAMPLERS}
    lanes = arm_config(ADOPTED)["environment"]["env_config"]["lanes_count"]
    summaries = {sampler: summarize(rows[sampler], lanes) for sampler in SAMPLERS}
    same = sum(x["slot"] == y["slot"] and x["anchor_lane"] == y["anchor_lane"]
               and abs(x["initial_distance"] - y["initial_distance"]) < 1e-9 and y["goal_resets"] == 1
               for x, y in zip(rows["anchor_first"], rows["slot_first"])) / EPISODES
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = report(summaries, same, lanes)
    (OUTPUT_DIR / "sampling_check.md").write_text(text, encoding="utf-8")
    with (OUTPUT_DIR / "sampling_check.json").open("w", encoding="utf-8") as handle:
        json.dump({"first_seed": FIRST_SEED, "episodes": EPISODES, "task_of": ADOPTED, "same_goal_share": same,
                   "self_check_section3": dict(first200), **summaries}, handle, indent=2)
    fields = ["sampler", "seed", "slot", "anchor_lane", "goal_resets", "initial_distance", "ego_lane", "slot_lane",
              "lane_changes_required", "lead_car_anchor", "blocked", "blockers", "anchor_speed", "slot_ahead"]
    with (OUTPUT_DIR / "sampling_episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for sampler in SAMPLERS:
            writer.writerows(rows[sampler])
    print(text)


if __name__ == "__main__":
    main()
