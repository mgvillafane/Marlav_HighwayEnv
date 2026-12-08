"""What happens when a task ends with ego beside its car (LEFT or RIGHT done) and the next task lies across or behind it.

    python -B track_b/checks/handover.py table --stage b3 [--out track_b/results/b3/handover.json]
    python -B track_b/checks/handover.py placed trackb_b3_r2 [--per-side 10]
    python -B track_b/checks/handover.py feasible trackb_b3_r2_seed7 --first-seed 42000 [--limit 12]
    python -B track_b/checks/handover.py sampled trackb_b4_r2 --first-seed 43000 [--tries 10] [--out <json>]

table     Reads a stage's test files only. Per tested run and seed: BACK after LEFT, BACK after RIGHT, LEFT -> RIGHT and
          RIGHT -> LEFT (successes / attempts), and the share of episodes ending in a crash within 1 s of a task
          switch, split by the task before it.
placed    Runs the 5 final models of a run prefix with practice placements (|offset| <= 5 m, the lane beside the
          car) whose first task is BACK, on each side of the car, on seeds from 10,000 (the monitoring range).
          Shows whether a one-sided failure depends on where ego is or on having just finished a task.
feasible  Replays a run's test episodes up to each LEFT -> RIGHT or RIGHT -> LEFT switch, then tries scripted plans on
          copies: gain (FASTER) or lose (SLOWER) 6-15 m on the car, change lanes one at a time to the target side,
          then match the slot's position and speed. Shows whether the crossing can be done from those states.
sampled   Replays a run prefix's test episodes (5 seeds) up to each LEFT -> RIGHT or RIGHT -> LEFT switch, as the test
          drove them (deterministic actions), then drives that task from the switch once more deterministically and
          --tries times with sampled actions (the policy's own action distribution, as in training). Shows whether
          the crossing fails only under deterministic actions, as the MetaDrive runs found (added 2026-12-07).
All four are read-only: nothing is trained and no file except --out is written.
"""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from track_b.stages import ROOT, STAGES, label, run_dir, run_name, test_runs

LEFT, IDLE, RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
LETTERS = {LEFT: "L", IDLE: "I", RIGHT: "R", FASTER: "F", SLOWER: "S"}
PAIRS = (("left", "back"), ("right", "back"), ("left", "right"), ("right", "left"))


def task(attempt):
    return "static" if attempt["goal_type"] == "static" else attempt["slot"]


def previous(rows, i):
    return task(rows[i - 1]) if rows[i]["task_index"] > 0 else "(first task)"


def table(args):
    first_seed = STAGES[args.stage]["test"]["first_seed"]
    result = {}
    for key in test_runs(args.stage):
        seeds = STAGES[key[0]]["seeds"]
        per_seed, quick, episodes = {}, Counter(), 0
        for seed in seeds:
            rows = json.loads((run_dir(run_name(*key, seed)) / f"test_{first_seed}_task_attempts.json").read_text())
            episodes += len({a["seed"] for a in rows})
            counts = {f"{p} -> {t}": [0, 0] for p, t in PAIRS}
            for i, a in enumerate(rows):
                pair = f"{previous(rows, i)} -> {task(a)}"
                if pair in counts:
                    counts[pair][0] += a["success"]
                    counts[pair][1] += 1
                if a["collision"] and a["task_seconds"] <= 1.0:
                    p = previous(rows, i)
                    quick["after left or right" if p in ("left", "right") else
                          "first task" if p == "(first task)" else "after another task"] += 1
            per_seed[seed] = counts
        result[label(args.stage, key)] = {
            "successes_and_attempts_per_seed": per_seed,
            "crash_within_1s_of_switch_share_of_episodes": {k: v / episodes for k, v in quick.items()},
        }
        print(f"\n## {label(args.stage, key)} (test {first_seed}+)")
        print("seed  " + "".join(f"{p + ' -> ' + t:>18s}" for p, t in PAIRS))
        for seed, counts in per_seed.items():
            print(f"{seed:4d}  " + "".join(f"{f'{s}/{n}':>18s}" for s, n in counts.values()))
        print("Crash within 1 s of a task switch, share of episodes: "
              + ", ".join(f"{k} {v / episodes:.1%}" for k, v in quick.most_common())
              + f" (total {sum(quick.values()) / episodes:.1%})")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nWrote {args.out}")


def load(name):
    from stable_baselines3 import PPO
    configuration = json.loads((run_dir(name) / "run.json").read_text())["environment"]
    return configuration, PPO.load(ROOT / f"task_wrapper/models/{name}.zip", device="cpu")


def placed(args):
    from task_wrapper.experiment import make_sequence_env
    for seed in (7, 107, 207, 307, 407):
        name = f"{args.prefix}_seed{seed}"
        configuration, model = load(name)
        configuration = copy.deepcopy(configuration)
        configuration["goal_config"]["task_distribution"]["practice_starts"] = {
            "probability": 1.0, "offset_range": [-40.0, 40.0], "min_same_lane_gap": 10.0, "speed": "match_car"}
        env = make_sequence_env(configuration)
        found = {"left": [], "right": []}
        episode_seed = 10_000
        while min(map(len, found.values())) < args.per_side and episode_seed < 40_000:
            obs, info = env.reset(seed=episode_seed)
            episode_seed += 1
            start = info.get("practice_start")
            car_lane = env.base.anchor.lane_index[2]
            if not start or info.get("task_kind") != "back" or abs(start["offset"]) > 5 or abs(start["lane"] - car_lane) != 1:
                continue
            side = "left" if start["lane"] < car_lane else "right"  # Lane indices grow to the right.
            if len(found[side]) >= args.per_side:
                continue
            actions, outcome = [], "timeout"
            for _ in range(200):
                action = int(model.predict(obs, deterministic=True)[0])
                actions.append(LETTERS[action])
                obs, _, terminated, truncated, info = env.step(action)
                if info["is_collision"]:
                    outcome = "collision"
                    break
                if info.get("task_sampled"):
                    outcome = "success"
                    break
                if terminated or truncated:
                    outcome = info.get("termination_reason") or "ended"
                    break
            found[side].append((outcome, "".join(actions[:5])))
        for side, runs in found.items():
            print(f"{name}: placed on the car's {side} with BACK first: {sum(o == 'success' for o, _ in runs)}/{len(runs)} "
                  f"succeed; first actions {', '.join(a for _, a in runs[:4])}")


def gap_along_car_lane(env):
    base, ego = env.base, env.base.highway.vehicle
    lane = base.highway.road.network.get_lane(base.anchor.lane_index)
    return lane.local_coordinates(ego.position)[0] - lane.local_coordinates(base.anchor.position)[0]


def scripted(env, mode, gap, side):
    ego, car = env.base.highway.vehicle, env.base.anchor
    target_lane = car.lane_index[2] + (1 if side == "right" else -1)
    phase = "along"
    for t in range(200):
        dx = gap_along_car_lane(env)
        if phase == "along":
            if (mode == "ahead" and dx >= gap) or (mode == "behind" and dx <= -gap):
                phase = "across"
            action = FASTER if mode == "ahead" else SLOWER
        if phase == "across":
            if ego.lane_index[2] == target_lane == ego.target_lane_index[2]:
                phase = "match"
            elif ego.target_lane_index[2] == ego.lane_index[2]:
                action = RIGHT if target_lane > ego.lane_index[2] else LEFT
            else:
                action = IDLE
        if phase == "match":
            desired = car.speed - max(-6.0, min(6.0, 0.6 * dx))
            action = (FASTER if ego.target_speed < desired - 1.25 else
                      SLOWER if ego.target_speed > desired + 1.25 else IDLE)
        _, _, terminated, truncated, info = env.step(action)
        if info["is_collision"]:
            return f"collision at {0.1 * (t + 1):.1f} s"
        if info.get("task_sampled") or info.get("termination_reason") == "ALL TASKS COMPLETE":
            return f"done at {0.1 * (t + 1):.1f} s"
        if terminated or truncated:
            return f"{info.get('termination_reason')} at {0.1 * (t + 1):.1f} s"
    return "not done in 20 s"


def feasible(args):
    from task_wrapper.experiment import make_sequence_env
    configuration, model = load(args.run)
    rows = json.loads((run_dir(args.run) / f"test_{args.first_seed}_task_attempts.json").read_text())
    seeds = sorted({a["seed"] for i, a in enumerate(rows)
                    if (previous(rows, i), task(a)) in (("left", "right"), ("right", "left"))})[:args.limit]
    env = make_sequence_env(configuration)
    plans = [(mode, gap) for mode in ("ahead", "behind") for gap in (6, 8, 10, 12, 15)]
    done_any = 0
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        while True:
            obs, _, terminated, truncated, info = env.step(int(model.predict(obs, deterministic=True)[0]))
            if terminated or truncated:
                print(seed, "episode ended before the switch")
                break
            completed = (info.get("completed_task") or {}).get("slot")
            if info.get("task_sampled") and {completed, info["task_kind"]} == {"left", "right"}:
                ego, car = env.base.highway.vehicle, env.base.anchor
                outcomes = {f"{m} {g} m": scripted(copy.deepcopy(env), m, g, info["task_kind"]) for m, g in plans}
                ok = [k for k, v in outcomes.items() if v.startswith("done")]
                done_any += bool(ok)
                print(f"{seed} {completed} -> {info['task_kind']}: ego {gap_along_car_lane(env):+.1f} m along, "
                      f"{ego.speed:.1f} m/s, car {car.speed:.1f} m/s | plans that complete it: {len(ok)}/{len(plans)} "
                      f"(e.g. ahead 10 m: {outcomes['ahead 10 m']}; behind 10 m: {outcomes['behind 10 m']})")
                break
    print(f"Switches where at least one plan completes the task: {done_any}/{len(seeds)}")


def drive_task(env, model, obs, deterministic):
    """Drive the current task to its end; returns success, collision or the termination reason."""
    for _ in range(400):
        obs, _, terminated, truncated, info = env.step(int(model.predict(obs, deterministic=deterministic)[0]))
        if info["is_collision"]:
            return "collision"
        if info.get("task_sampled") or info.get("termination_reason") == "ALL TASKS COMPLETE":
            return "success"
        if terminated or truncated:
            return info.get("termination_reason") or "ended"
    return "not done"


def sampled_one(job):
    name, first_seed, tries = job
    import torch
    from task_wrapper.experiment import make_sequence_env
    configuration, model = load(name)
    rows = json.loads((run_dir(name) / f"test_{first_seed}_task_attempts.json").read_text())
    seeds = sorted({a["seed"] for i, a in enumerate(rows)
                    if (previous(rows, i), task(a)) in (("left", "right"), ("right", "left"))})
    env = make_sequence_env(configuration)
    switches = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        while True:
            obs, _, terminated, truncated, info = env.step(int(model.predict(obs, deterministic=True)[0]))
            if terminated or truncated:
                break
            completed = (info.get("completed_task") or {}).get("slot")
            if info.get("task_sampled") and {completed, info["task_kind"]} == {"left", "right"}:
                torch.manual_seed(seed)
                switches.append({"episode": seed, "pair": f"{completed}->{info['task_kind']}",
                                 "deterministic": drive_task(copy.deepcopy(env), model, obs, True),
                                 "sampled": [drive_task(copy.deepcopy(env), model, obs, False) for _ in range(tries)]})
                break
    return name, switches


def sampled(args):
    from multiprocessing import Pool
    names = [f"{args.prefix}_seed{seed}" for seed in (7, 107, 207, 307, 407)]
    with Pool(len(names)) as pool:
        results = dict(pool.map(sampled_one, [(name, args.first_seed, args.tries) for name in names]))
    summary = {}
    for name, switches in results.items():
        tries = [o for s in switches for o in s["sampled"]]
        summary[name] = {"switches": len(switches),
                         "deterministic_success": sum(s["deterministic"] == "success" for s in switches),
                         "sampled_success": sum(o == "success" for o in tries), "sampled_tries": len(tries),
                         "sampled_collision": sum(o == "collision" for o in tries),
                         "switches_with_a_sampled_success": sum("success" in s["sampled"] for s in switches)}
        m = summary[name]
        print(f"{name}: {m['switches']} crossings; deterministic {m['deterministic_success']}/{m['switches']}; "
              f"sampled {m['sampled_success']}/{m['sampled_tries']} succeed, {m['sampled_collision']} crash; "
              f"switches with at least one sampled success {m['switches_with_a_sampled_success']}/{m['switches']}")
    if args.out:
        args.out.write_text(json.dumps({"first_seed": args.first_seed, "tries": args.tries, "summary": summary,
                                        "switches": results}, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("table")
    t.add_argument("--stage", choices=sorted(STAGES), required=True)
    t.add_argument("--out", type=Path)
    p = sub.add_parser("placed")
    p.add_argument("prefix")
    p.add_argument("--per-side", type=int, default=10)
    f = sub.add_parser("feasible")
    f.add_argument("run")
    f.add_argument("--first-seed", type=int, required=True)
    f.add_argument("--limit", type=int, default=12)
    d = sub.add_parser("sampled")
    d.add_argument("prefix")
    d.add_argument("--first-seed", type=int, required=True)
    d.add_argument("--tries", type=int, default=10)
    d.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"table": table, "placed": placed, "feasible": feasible, "sampled": sampled}[args.command](args)


if __name__ == "__main__":
    main()
