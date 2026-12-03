"""Is a goal achievable by ego's own mechanism? (Step 10a redone, 2026-12-03; evaluation only, no training.)

The user's point: some sampled goals cannot be done at all (LEFT then RIGHT of the same car means driving through
it), and the only existing check, ``goal_time_needed``, is a kinematic estimate that cannot see that. This check
uses the simulator itself. From the exact current moment it drives a set of plans on copies of the episode, with
ego's real actions (lane left/right, one speed step faster/slower, idle; 10-25 m/s; no reverse) and the real
traffic, which reacts to ego as it would. A goal is **feasible** if some plan reaches the slot and holds it for the
required time before the goal's time limit, without a crash. A found plan is a proof; "infeasible" means no plan in
the library succeeded, so it is a judgement, checked against what the learned models managed (a goal a model
reached that the check calls infeasible is a miss of the check).

The plans:
- ``scripted``: the scripted reference driver as it is, first, so the check finds at least what it finds.
- ``Plan(via, offset, align, clearance)``: a privileged driver. It reaches the slot's lane directly (``via`` None)
  or through another lane first (around the car, or across behind it). Until it is in the slot's lane it aims at a
  point ``offset`` m ahead of (+) or behind (-) the slot. With ``align`` it enters the slot's lane only once within
  ALIGN_WINDOW of that point. Lane changes need ``clearance`` (loose or strict gaps, growing with closing speed).
  Speed follows the slot (anchor speed plus GAIN times the along-road error) and keeps a safe gap to the car ahead,
  as the scripted driver does.

Plans run on deep copies of the environment; the episode itself never moves. Each copy is advanced exactly as
``env.step`` advances it, without building observations or rewards, and the goal is judged by the same rule as
``env.step`` (test_feasibility checks that both give the same outcome, step for step).

    python -m baseline_dynamic_reach.feasibility time --first 10000 --count 100
"""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from baseline_dynamic_waypoint.scripted import scripted_action

LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = range(5)
OFFSETS = (0.0, -8.0, 8.0, -20.0, 20.0)  # m ahead of (+) or behind (-) the slot, while not yet in its lane.
# Lane-change gaps: ahead m, behind m, s of closing speed. "tight" is for the search only: the learned models change
# lanes with a car 6.7 m behind and follow at a 9.7 m centre gap at 24 m/s (seen on goals the plans missed), and
# the simulator allows anything that does not collide.
CLEARANCES = {"loose": (12.0, 6.0, 0.0), "strict": (15.0, 10.0, 2.0), "tight": (6.0, 4.0, 0.0)}
FOLLOW = {"normal": (12.0, 0.8, 9.0), "close": (6.0, 0.3, 5.0)}  # cap speed below m + s*speed; brake hard below m.
ALIGN_WINDOW = 5.0  # m
GAIN = 0.5          # 1/s, as the scripted driver
SCRIPTED = "scripted"


@dataclass(frozen=True)
class Plan:
    via: int | None
    offset: float
    align: bool
    clearance: str

    def __str__(self):
        route = "direct" if self.via is None else f"via lane {self.via}"
        return f"{route}, aim {self.offset:+g} m, {'align' if self.align else 'no align'}, {self.clearance}"


def plans(env):
    """The scripted driver, then every privileged plan that can differ from the others for this goal."""
    lanes = env.env_config["lanes_count"]
    ego_lane = env.highway.vehicle.lane_index[2]
    vias = [None] + [lane for lane in range(lanes) if lane not in (env.goal_lane, ego_lane)]
    # Ordered by offset first (the slot itself, then nearer points), so the plans that most often succeed come
    # early (seen on 100 reset goals); the order changes only the computing time, never a verdict.
    return [SCRIPTED] + [Plan(via, offset, align, clearance) for offset in OFFSETS for via in vias
                         for align in (False, True) for clearance in CLEARANCES]


def _lane_clear(env, lane_id, clearance):
    if not 0 <= lane_id < env.env_config["lanes_count"]:
        return False
    ahead, behind, tau = CLEARANCES[clearance]
    ego = env.highway.vehicle
    for car in env.highway.road.vehicles:
        if car is ego or lane_id not in (car.lane_index[2], car.target_lane_index[2]):
            continue
        dx = car.position[0] - ego.position[0]
        limit = ahead + tau * max(0.0, ego.speed - car.speed) if dx >= 0 else behind + tau * max(0.0, car.speed - ego.speed)
        if abs(dx) < limit:
            return False
    return True


def _leader(env, lane_id):
    ego = env.highway.vehicle
    ahead = [(car.position[0] - ego.position[0], car) for car in env.highway.road.vehicles
             if car is not ego and lane_id in (car.lane_index[2], car.target_lane_index[2])
             and car.position[0] > ego.position[0]]
    return min(ahead, key=lambda pair: pair[0], default=(np.inf, None))


class Driver:
    """One privileged plan, closed loop on the true state."""

    def __init__(self, plan):
        self.plan, self.follow = plan, "normal"

        self.via_done = plan.via is None

    def __call__(self, env):
        plan, ego, anchor = self.plan, env.highway.vehicle, env.anchor
        lane_now, lane_target = ego.lane_index[2], ego.target_lane_index[2]
        changing = lane_now != lane_target
        if not self.via_done and lane_now == plan.via and not changing:
            self.via_done = True
        target = env.goal_lane if self.via_done else plan.via
        slot_lane = env.highway.road.network.get_lane(env.slot_lane_index)
        ego_s = slot_lane.local_coordinates(ego.position)[0]
        slot_s = slot_lane.local_coordinates(env.goal_position)[0]
        settled = lane_now == env.goal_lane and not changing
        aim = slot_s if settled else slot_s + plan.offset
        if target != lane_target and not changing:
            ready = not (plan.align and target == env.goal_lane) or abs(ego_s - aim) < ALIGN_WINDOW
            step = -1 if target < lane_target else 1
            if ready and _lane_clear(env, lane_target + step, plan.clearance):
                return LANE_LEFT if step < 0 else LANE_RIGHT
        desired = anchor.speed + GAIN * (aim - ego_s)
        for lane_id in {lane_now, lane_target}:
            gap, leader = _leader(env, lane_id)
            base, seconds, hard = FOLLOW[self.follow]
            if leader is not None and gap < base + seconds * ego.speed:
                desired = min(desired, leader.speed if gap > hard else 10.0)
        desired = float(np.clip(desired, 10.0, 25.0))
        if ego.target_speed < desired - 0.5:
            return FASTER
        if ego.target_speed > desired + 0.5:
            return SLOWER
        return IDLE


def driver(plan):
    return (lambda env: scripted_action(env)) if plan == SCRIPTED else Driver(plan)


class Macro:
    """One search step: head for `lane` (one change at a time, when clear) and follow a point `offset` m from the
    slot, for SEARCH_STEP seconds. The plans' speed rule, with the tight gaps the learned models use."""

    def __init__(self, lane, offset, clearance="tight", follow="close"):
        self.lane, self.offset, self.clearance, self.follow = lane, offset, clearance, follow

    def __call__(self, env):
        ego, anchor = env.highway.vehicle, env.anchor
        lane_now, lane_target = ego.lane_index[2], ego.target_lane_index[2]
        if self.lane != lane_target and lane_now == lane_target:
            step = -1 if self.lane < lane_target else 1
            if _lane_clear(env, lane_target + step, self.clearance):
                return LANE_LEFT if step < 0 else LANE_RIGHT
        slot_lane = env.highway.road.network.get_lane(env.slot_lane_index)
        ego_s = slot_lane.local_coordinates(ego.position)[0]
        aim = slot_lane.local_coordinates(env.goal_position)[0] + self.offset
        desired = anchor.speed + GAIN * (aim - ego_s)
        for lane_id in {lane_now, lane_target}:
            gap, leader = _leader(env, lane_id)
            base, seconds, hard = FOLLOW[self.follow]
            if leader is not None and gap < base + seconds * ego.speed:
                desired = min(desired, leader.speed if gap > hard else 10.0)
        desired = float(np.clip(desired, 10.0, 25.0))
        if ego.target_speed < desired - 0.5:
            return FASTER
        if ego.target_speed > desired + 0.5:
            return SLOWER
        return IDLE


SEARCH_STEP = 1.0  # s per search step
SEARCH_WIDTH = 10  # partial drives kept after each step
SEARCH_AIMS = (0.0, -8.0, 8.0, -20.0, 20.0, -40.0, 40.0)


def _progress(env):
    """How promising a partial drive is (higher is better): near the slot, in its lane, at the anchor's speed."""
    ego = env.highway.vehicle
    slot_lane = env.highway.road.network.get_lane(env.slot_lane_index)
    along = abs(slot_lane.local_coordinates(env.goal_position)[0] - slot_lane.local_coordinates(ego.position)[0])
    return -(along + 15.0 * abs(ego.lane_index[2] - env.goal_lane) + 2.0 * abs(ego.speed - env.anchor.speed)) \
        + 5.0 * env.hold_steps


def search(env, seconds):
    """Beam search over search steps (a target lane and a point to follow, each held for SEARCH_STEP s), keeping the
    SEARCH_WIDTH most promising partial drives that have not crashed, one per (lane, 10 m, 2.5 m/s) cell.
    Returns (success, decisions)."""
    frequency = env.env_config["policy_frequency"]
    total, per = int(round(seconds * frequency)), int(round(SEARCH_STEP * frequency))
    lanes = env.env_config["lanes_count"]
    frontier, used = [env], 0
    while frontier and used < total:
        n = min(per, total - used)
        children = []
        for node in frontier:
            for lane in range(lanes):
                for offset in SEARCH_AIMS:
                    trial = deepcopy(node)
                    ok, decisions, ending = rollout(trial, Macro(lane, offset), n / frequency)
                    if ok:
                        return True, used + decisions
                    if ending == "timeout":
                        children.append((_progress(trial), trial))
        used += n
        children.sort(key=lambda pair: -pair[0])
        frontier, cells = [], set()
        for _, trial in children:
            ego = trial.highway.vehicle
            cell = (ego.lane_index[2], int(ego.position[0] // 10), int(ego.speed // 2.5))
            if cell not in cells:
                cells.add(cell)
                frontier.append(trial)
            if len(frontier) == SEARCH_WIDTH:
                break
    return False, None


def seconds_left(env):
    """Time left for the current goal: its own limit in a chain, the episode's limit otherwise."""
    if getattr(env, "chain", None) is not None:
        return env.goal_start_time + env.chain["per_goal_seconds"] - env.highway.time
    return env.env_config["duration"] - env.highway.time


def rollout(env, act, seconds):
    """Drive `env` (a copy) with `act` for up to `seconds`, advancing and judging it exactly as env.step does.
    Returns (success, decisions, how it ended)."""
    highway = env.highway
    frequency = env.env_config["policy_frequency"]
    hold, gap = env.hold_steps, env.hold_gap_steps
    for decision in range(1, int(round(seconds * frequency)) + 1):
        action = act(env)
        highway.time += 1 / frequency
        highway._simulate(action)
        lost = env.anchor_lost()
        if not lost:
            env._update_goal()
        collision = bool(highway.vehicle.crashed)
        inside = not (collision or lost) and env.in_slot()
        if inside:
            hold, gap = hold + 1, 0
        else:
            gap += 1
            if collision or lost or gap > env.hold_grace_steps:
                hold = 0
        env.hold_steps, env.hold_gap_steps = hold, gap  # The scripted driver and env.in_slot read only geometry.
        if inside and hold >= env.hold_required and env._success_allowed():
            return True, decision, "reached"
        if collision:
            return False, decision, "crash"
        if lost:
            return False, decision, "anchor lost"
    return False, int(round(seconds * frequency)), "timeout"


@dataclass
class Verdict:
    feasible: bool
    plan: str | None      # the first plan that succeeded
    decisions: int | None  # how long it took
    tried: int
    endings: dict          # how the failed plans ended
    wall: float            # seconds of computing


def check(env, seconds=None, plan_list=None, use_search=True):
    """Feasibility of the goal installed in `env`, from its current state, within `seconds` (default: the goal's
    own time left): the plans first, then (if none succeeds) the search. `env` is not changed."""
    seconds = seconds_left(env) if seconds is None else seconds
    start, endings = time.perf_counter(), Counter()
    candidates = plans(env) if plan_list is None else plan_list
    for tried, plan in enumerate(candidates, 1):
        trial = deepcopy(env)
        trial.chain = None  # A reached goal ends the copy; it never draws a next goal.
        ok, decisions, ending = rollout(trial, driver(plan), seconds)
        if ok:
            return Verdict(True, str(plan), decisions, tried, dict(endings), time.perf_counter() - start)
        endings[ending] += 1
    if use_search:
        trial = deepcopy(env)
        trial.chain = None
        ok, decisions = search(trial, seconds)
        if ok:
            return Verdict(True, "search", decisions, len(candidates) + 1, dict(endings), time.perf_counter() - start)
    return Verdict(False, None, None, len(candidates) + use_search, dict(endings), time.perf_counter() - start)


def check_candidate(env, car_index, slot, seconds=None):
    """Feasibility of a goal not yet installed: `slot` of road.vehicles[car_index], from now (default: a full goal's
    time, the chain's per-goal limit or the episode's). `env` is not changed."""
    trial = deepcopy(env)
    car = trial.highway.road.vehicles[car_index]
    if car is not trial.anchor:
        trial.anchor.enable_lane_change = True  # As a chain switch does: the old anchor is ordinary traffic again.
    trial._install_goal(car, slot)
    if seconds is None:
        seconds = trial.chain["per_goal_seconds"] if getattr(trial, "chain", None) else trial.env_config["duration"]
    trial.chain = None
    return check(trial, seconds)


def timing(args):
    """Verdicts and computing time for goals drawn at reset (default seeds: the spent 10a sampling-check range)."""
    from baseline_dynamic_reach.config import arm_config
    from baseline_dynamic_reach.environment import ReachEnv
    env = ReachEnv(**deepcopy(arm_config(args.arm)["environment"]))
    rows = []
    try:
        for seed in range(args.first, args.first + args.count):
            env.reset(seed=seed)
            verdict = check(env)
            rows.append({"seed": seed, "slot": env.slot, **verdict.__dict__})
    finally:
        env.close()
    walls = [row["wall"] for row in rows]
    summary = {"goals": len(rows), "feasible": sum(row["feasible"] for row in rows),
               "found_by_scripted": sum(row["plan"] == SCRIPTED for row in rows),
               "wall_mean": float(np.mean(walls)), "wall_max": float(np.max(walls)),
               "wall_mean_infeasible": float(np.mean([r["wall"] for r in rows if not r["feasible"]] or [0.0]))}
    print(json.dumps(summary, indent=1))
    for row in rows:
        if not row["feasible"] or row["plan"] != SCRIPTED:
            print(row["seed"], row["slot"], row["feasible"], row["plan"], row["endings"], f"{row['wall']:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("time")
    t.add_argument("--arm", default="O3_c1w0t4_n256_h10")  # Any arm on the hold task; only its environment is used.
    t.add_argument("--first", type=int, default=10_000)
    t.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"time": timing}[args.command](args)


if __name__ == "__main__":
    main()
