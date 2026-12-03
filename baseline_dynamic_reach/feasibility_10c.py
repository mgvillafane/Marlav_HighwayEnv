"""Step 10c re-scored by feasibility (2026-12-03; evaluation only, added after the results, not part of any bar).

Every goal the 10c test and the 10c chain re-run posed is checked with feasibility.check at the moment it began:
- ``test``: the 500 test goals (seeds 80,000-80,499). A goal at reset is the same for every policy, so each is
  checked once.
- ``chains``: the chain re-run (the fine-tune, chain seeds 81,000-81,499, 3 conditions, 8 seeds and the scripted
  driver) is replayed exactly, and every goal is checked when it starts: goal 1 once per chain seed (it is the
  reset goal, the same for every policy and condition), each later goal inside the replay of the policy that
  reached the goal before it. Replayed outcomes are checked against chain.py's saved rows.
- ``search``: the second stage, added after the plans alone missed goals the models reached: the search
  (feasibility.search) on every goal the plans could not do. The plans-only verdict is kept as feasible_plans.
- ``report``: success and chain drop on feasible goals only, next to the published numbers, and the check's
  misses (goals a policy reached that the check calls infeasible).

Nothing is selected with these episodes and no new seeds are used: the same episodes are replayed and labelled.

    python -m baseline_dynamic_reach.feasibility_10c test
    python -m baseline_dynamic_reach.feasibility_10c chains
    python -m baseline_dynamic_reach.feasibility_10c search
    python -m baseline_dynamic_reach.feasibility_10c report
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline_dynamic_reach.config import FINETUNE_ARM, RESULTS_DIR, STEP10_SEEDS, run_name

OUT = RESULTS_DIR / "step10" / "feasibility"
TEST_DIR = RESULTS_DIR / "step10" / "holdtest"
CHAIN_DIR = RESULTS_DIR / "step10" / "chains"
TEST_FIRST, TEST_COUNT = 80_000, 500
CHAIN_FIRST, CHAIN_COUNT = 81_000, 500
HOLD_ARM = "O3_c1w0t4_n256_h10"  # The hold task's environment (every 10c arm has the same one).
BLOCK = 125                      # Chains per replay job, for load balance.
FIELDS = ("feasible", "plan", "decisions", "tried", "wall")


def reset_goals(first, count):
    """Check the goal drawn at reset for each seed (the same for every policy)."""
    from baseline_dynamic_reach.environment import ReachEnv
    from baseline_dynamic_reach.config import arm_config
    from baseline_dynamic_reach.feasibility import check
    env = ReachEnv(**deepcopy(arm_config(HOLD_ARM)["environment"]))
    rows = []
    try:
        for seed in range(first, first + count):
            env.reset(seed=seed)
            verdict = check(env)
            rows.append({"seed": seed, "slot": env.slot, **{k: getattr(verdict, k) for k in FIELDS}})
    finally:
        env.close()
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_test(args):
    blocks = [(first, min(BLOCK // 5, TEST_FIRST + TEST_COUNT - first))
              for first in range(TEST_FIRST, TEST_FIRST + TEST_COUNT, BLOCK // 5)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for part in pool.map(reset_goals, *zip(*blocks)) for row in part]
    write(OUT / "test_goals.csv", rows)
    print(f"test: {sum(r['feasible'] for r in rows)} of {len(rows)} goals feasible")


def replay(job):
    """Replay one policy's chains in one condition; check every later goal when it starts."""
    from baseline_dynamic_reach import chain
    from baseline_dynamic_reach.feasibility import check
    name, condition, first, count = job
    env = chain.make_env(condition, arm=FINETUNE_ARM)
    act = chain.policy(name, env)
    rows = []
    try:
        for chain_seed in range(first, first + count):
            obs, info = env.reset(seed=chain_seed)
            # Goal 1 is the reset goal, checked once per chain seed in chain_goal1.csv.
            current = {"policy": name, "condition": condition, "chain": chain_seed, "goal": 1, "from_slot": "start",
                       "slot": env.slot, "replayed": None, **{k: None for k in FIELDS}}
            rows.append(current)
            while True:
                slot_before = env.slot
                obs, _, terminated, truncated, info = env.step(act(obs))
                if info.get("goal_switched"):
                    current["replayed"] = "S"
                    verdict = check(env)
                    current = {"policy": name, "condition": condition, "chain": chain_seed, "goal": env.goal_index,
                               "from_slot": slot_before, "slot": env.slot, "replayed": None,
                               **{k: getattr(verdict, k) for k in FIELDS}}
                    rows.append(current)
                    continue
                if terminated or truncated:
                    current["replayed"] = chain.outcome_of(info)
                    break
    finally:
        env.close()
    return rows


def run_chains(args):
    from baseline_dynamic_reach.chain import CONDITIONS, SCRIPTED
    names = [run_name(FINETUNE_ARM, seed) for seed in STEP10_SEEDS] + [SCRIPTED]
    jobs = [(name, condition, first, min(BLOCK, CHAIN_FIRST + CHAIN_COUNT - first))
            for condition in CONDITIONS for name in names
            for first in range(CHAIN_FIRST, CHAIN_FIRST + CHAIN_COUNT, BLOCK)]
    goal1 = [(first, min(BLOCK // 5, CHAIN_FIRST + CHAIN_COUNT - first))
             for first in range(CHAIN_FIRST, CHAIN_FIRST + CHAIN_COUNT, BLOCK // 5)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        first_goals = pool.map(reset_goals, *zip(*goal1))
        later = pool.map(replay, jobs)
        rows = [row for part in later for row in part]
        firsts = [row for part in first_goals for row in part]
    write(OUT / "chain_goal1.csv", firsts)
    write(OUT / "chain_goals.csv", rows)
    print(f"chains: {len(rows)} goal rows, {len(firsts)} first goals")


def _search_now(env):
    from baseline_dynamic_reach.feasibility import search, seconds_left
    import time
    start = time.perf_counter()
    trial = deepcopy(env)
    trial.chain = None
    ok, decisions = search(trial, seconds_left(env))
    return ok, decisions, time.perf_counter() - start


def search_reset(seeds):
    """The search, for reset goals the plans could not do."""
    from baseline_dynamic_reach.environment import ReachEnv
    from baseline_dynamic_reach.config import arm_config
    env = ReachEnv(**deepcopy(arm_config(HOLD_ARM)["environment"]))
    found = {}
    try:
        for seed in seeds:
            env.reset(seed=seed)
            found[seed] = _search_now(env)
    finally:
        env.close()
    return found


def search_replay(job):
    """Replay one policy's chains and run the search on the later goals the plans could not do."""
    from baseline_dynamic_reach import chain
    name, condition, chains, todo = job
    env = chain.make_env(condition, arm=FINETUNE_ARM)
    act = chain.policy(name, env)
    found = {}
    try:
        for chain_seed in chains:
            obs, info = env.reset(seed=chain_seed)
            while True:
                obs, _, terminated, truncated, info = env.step(act(obs))
                if info.get("goal_switched"):
                    if (chain_seed, env.goal_index) in todo:
                        found[(name, condition, chain_seed, env.goal_index)] = _search_now(env)
                    continue
                if terminated or truncated:
                    break
    finally:
        env.close()
    return found


def _apply(rows, key_of, found):
    """Keep the plans-only verdict as feasible_plans; a goal the search did becomes feasible with plan 'search'."""
    for row in rows:
        row["feasible_plans"] = row.get("feasible_plans", row["feasible"])
        result = found.get(key_of(row))
        if result is not None:
            ok, decisions, wall = result
            row["wall"] = float(row["wall"]) + wall
            row["tried"] = int(row["tried"]) + 1
            if ok:
                row.update(feasible=True, plan="search", decisions=decisions)
    return rows


def run_search(args):
    """Second stage (2026-12-03): the search on every goal the plans could not do."""
    test, firsts, goals = read(OUT / "test_goals.csv"), read(OUT / "chain_goal1.csv"), read(OUT / "chain_goals.csv")
    reset_todo = [int(r["seed"]) for r in test + firsts if r["feasible"] == "False"]
    later_todo = {}
    for r in goals:
        if r["goal"] != "1" and r["feasible"] == "False":
            later_todo.setdefault((r["policy"], r["condition"]), set()).add((int(r["chain"]), int(r["goal"])))
    jobs = []
    for (name, condition), todo in later_todo.items():
        chains = sorted({c for c, _ in todo})
        for i in range(0, len(chains), 10):
            part = chains[i:i + 10]
            jobs.append((name, condition, part, {key for key in todo if key[0] in part}))
    jobs.sort(key=lambda job: -len(job[3]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        resets = pool.map(search_reset, [reset_todo[i:i + 1] for i in range(len(reset_todo))])
        later = pool.map(search_replay, jobs)
        found_later = {k: v for part in later for k, v in part.items()}
        found_reset = {k: v for part in resets for k, v in part.items()}
    write(OUT / "test_goals.csv", _apply(test, lambda r: int(r["seed"]), found_reset))
    write(OUT / "chain_goal1.csv", _apply(firsts, lambda r: int(r["seed"]), found_reset))
    write(OUT / "chain_goals.csv", _apply(goals, lambda r: (r["policy"], r["condition"], int(r["chain"]), int(r["goal"])),
                                          found_later))
    searched = len(found_later) + len(found_reset)
    print(f"search: {sum(v[0] for v in found_reset.values())} of {len(found_reset)} reset goals and "
          f"{sum(v[0] for v in found_later.values())} of {len(found_later)} later goals now feasible "
          f"({searched} searched)")


def run_report(args):
    import pandas as pd
    from baseline_dynamic_reach.grid import paired
    lines = ["# Step 10c re-scored by feasibility (added 2026-12-03, after the results; not part of any bar)", "",
             "Every goal is checked with `feasibility.check` when it began: a goal is feasible if some plan in the check's "
             "library, driven on a copy of the episode with ego's real actions and the real traffic, reaches the slot and "
             "holds it within the goal's time limit without a crash. The same episodes are replayed and labelled; no new "
             "seeds are used.", ""]
    result = {}
    # --- single goals
    test = pd.read_csv(OUT / "test_goals.csv")
    feasible_seeds = set(test[test.feasible].seed)
    lines += ["## The 10c test (500 goals, seeds 80,000–80,499)", "",
              f"Feasible: {len(feasible_seeds)} of {len(test)} ({len(feasible_seeds) / len(test):.1%}); proved by the scripted "
              f"driver {(test.plan == 'scripted').sum()}, by the other plans "
              f"{(~test.plan.isin(['scripted', 'search']) & test.feasible).sum()}, by the search {(test.plan == 'search').sum()}. "
              f"Infeasible by slot: {test[~test.feasible].slot.value_counts().to_dict() or 'none'}.", "",
              "| Policy | Success, all 500 goals | Success, feasible goals only | Reached goals the check calls infeasible |",
              "|---|---|---|---|"]
    per_seed = {}
    for label in ("finetune", "scratch", "zero_shot", "scripted"):
        frames = [pd.read_csv(path) for path in sorted((TEST_DIR / label).glob("*.csv"))]
        frame = pd.concat(frames)
        on = frame[frame.seed.isin(feasible_seeds)]
        misses = frame[~frame.seed.isin(feasible_seeds) & (frame.outcome == "S")]
        lines.append(f"| {label} | {(frame.outcome == 'S').mean():.1%} | {(on.outcome == 'S').mean():.1%} | {len(misses)} |")
        per_seed[label] = {run: (part[part.seed.isin(feasible_seeds)].outcome == "S").mean()
                           for run, part in frame.groupby("run")}
    diff = paired([f - s for f, s in zip(per_seed["finetune"].values(), per_seed["scratch"].values())])
    result["test"] = {"feasible": len(feasible_seeds), "goals": len(test), "finetune_minus_scratch_feasible": diff}
    lines += ["", f"Fine-tune minus scratch on feasible goals only, paired by seed: {100 * diff['mean']:+.1f} pts "
              f"(95% interval {100 * diff['ci95'][0]:+.1f} to {100 * diff['ci95'][1]:+.1f}, p {diff['p']:.2g}, ahead "
              f"{diff['ahead']}/{diff['n']}).", ""]
    # --- chains
    goals = pd.read_csv(OUT / "chain_goals.csv")
    firsts = pd.read_csv(OUT / "chain_goal1.csv").set_index("seed")
    saved = pd.read_csv(CHAIN_DIR / "goals.csv")
    merged = goals.merge(saved[["policy", "condition", "chain", "goal", "outcome", "gap_m"]],
                         on=["policy", "condition", "chain", "goal"], how="left")
    mismatches = int((merged.replayed != merged.outcome).sum())
    first_rows = merged[merged.goal == 1].copy()
    first_rows["feasible"] = first_rows.chain.map(firsts.feasible)
    later = merged[merged.goal > 1].copy()
    along = {"front": 20.0, "back": -15.0, "left": 0.0, "right": 0.0}
    later["kind"] = [("cross the car" if c == "same car" and {f, s} == {"left", "right"} else
                      "fall back" if g + along[s] < -3 else "ahead")
                     for c, f, s, g in zip(later.condition, later.from_slot, later.slot, later.gap_m)]
    lines += ["## The 10c chain re-run (chain seeds 81,000–81,499)", "",
              f"Replayed outcomes against chain.py's saved rows: {mismatches} mismatches over {len(merged)} goals. "
              f"First goals feasible: {int(firsts.feasible.sum())} of {len(firsts)}.", "",
              "**Later goals that are feasible**, by what they ask of ego (model: 8 seeds pooled):", "",
              "| Condition | Kind | Model goals | Feasible | Model reached, feasible goals | Model crash, feasible goals | "
              "Scripted goals | Scripted feasible |", "|---|---|---|---|---|---|---|---|"]
    model = later[later.policy != "scripted"]
    scripted = later[later.policy == "scripted"]
    for condition in ("new car", "same car", "origin kept"):
        for kind in ("ahead", "fall back", "cross the car"):
            m = model[(model.condition == condition) & (model.kind == kind)]
            s = scripted[(scripted.condition == condition) & (scripted.kind == kind)]
            if not len(m):
                continue
            f = m[m.feasible.astype(bool)]
            scripted_feasible = f"{s.feasible.astype(bool).mean():.1%}" if len(s) else "–"
            lines.append(f"| {condition} | {kind} | {len(m)} | {m.feasible.astype(bool).mean():.1%} | "
                         f"{(f.outcome == 'S').mean():.1%} | {(f.outcome == 'C').mean():.1%} | {len(s)} | "
                         f"{scripted_feasible} |")
    score = lambda x: float(((x.outcome == "S").astype(int) - (x.outcome == "C").astype(int)).mean())
    lines += ["", "**Drop (goal 1 − goals 2–5), all goals against feasible goals only** (model, paired over 8 seeds; "
              "goal 1 counts only where feasible in the second column):", "",
              "| Condition | Published drop (all goals) | Drop on feasible goals | 95% interval | p | Below 0.20? |",
              "|---|---|---|---|---|---|"]
    result["chains"] = {"mismatches": mismatches}
    for condition in ("new car", "same car", "origin kept"):
        drops_all, drops_feasible = [], []
        for policy, part in model[model.condition == condition].groupby("policy"):
            one = first_rows[(first_rows.policy == policy) & (first_rows.condition == condition)]
            drops_all.append(score(one) - score(part))
            drops_feasible.append(score(one[one.feasible.astype(bool)]) - score(part[part.feasible.astype(bool)]))
        test_all, test_f = paired(drops_all), paired(drops_feasible)
        result["chains"][condition] = {"all": test_all, "feasible": test_f}
        lines.append(f"| {condition} | {test_all['mean']:+.3f} | {test_f['mean']:+.3f} | {test_f['ci95'][0]:+.3f} to "
                     f"{test_f['ci95'][1]:+.3f} | {test_f['p']:.2g} | {'yes' if test_f['ci95'][1] < 0.20 else 'no'} |")
    reached_infeasible = later[(~later.feasible.astype(bool)) & (later.outcome == "S")]
    lines += ["", f"**Misses of the check:** later goals a policy reached that the check calls infeasible: "
              f"{len(reached_infeasible)} of {int((~later.feasible.astype(bool)).sum())} infeasible later goals "
              f"({reached_infeasible.groupby('policy').size().to_dict() if len(reached_infeasible) else 'none'}).", ""]
    found = later[later.feasible.astype(bool)].plan.value_counts()
    by_search = int(found.get("search", 0))
    lines += [f"What proved later goals feasible: the scripted driver {int(found.get('scripted', 0))}, the other plans "
              f"{int(found.sum() - found.get('scripted', 0) - by_search)}, the search {by_search}. Computing time per "
              f"later goal: median {later.wall.median():.1f} s, mean {later.wall.mean():.1f} s.", ""]
    if "feasible_plans" in later:
        plans_only = later[~later.feasible_plans.astype(str).eq("True")]
        missed_before = int((plans_only.outcome == "S").sum())
        lines += [f"With the plans alone (before the search was added), {len(plans_only)} later goals were called "
                  f"infeasible and a policy reached {missed_before} of them.", ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("test", "chains", "search", "report"))
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"test": run_test, "chains": run_chains, "search": run_search, "report": run_report}[args.command](args)


if __name__ == "__main__":
    main()
