"""Can the sampled tasks be done in traffic? A rule-based driver that knows every car's position tries them.

    python -B -m traffic_tasks.check_achievable --episodes 500

A task counts as achievable if the driver finishes it in any of its attempts within its time limit, using the same five
actions as the policy. A failure does not prove a task impossible, so the result is a lower bound. Never used to train.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from traffic_tasks.environment import make_env

LEFT, IDLE, RIGHT, FASTER, SLOWER = range(5)
BESIDE = 13.0
# (preferred side or end: -1, 1 or 0 for the nearest; seconds of gap kept; metres kept when changing lane)
STYLES = ((0, 1.0, 4.0), (-1, 1.0, 4.0), (1, 1.0, 4.0), (0, 0.6, 2.0), (-1, 0.6, 2.0), (1, 0.6, 2.0))

SEARCHES = 60  # Further tries with randomly changing styles, for the tasks no fixed style finishes.


class Driver:
    def __init__(self, env, style, rng=None):
        self.env, (self.prefer, self.seconds, self.margin) = env, style
        self.task, self.end, self.rng, self.decisions = None, 0, rng, 0

    def lane_is_clear(self, lane):
        ego = self.env.base.highway.vehicle
        for car in self.env.base.traffic:
            if car.lane_index[2] != lane and car.target_lane_index[2] != lane:
                continue
            gap = car.position[0] - ego.position[0]
            closing = ego.speed - car.speed if gap > 0 else car.speed - ego.speed
            if abs(gap) - car.LENGTH < self.margin + self.seconds * max(0.0, closing):
                return False
        return True

    def plan(self):
        """(lane to be in, position along the road to aim for, speed there)"""
        base, ego = self.env.base, self.env.base.highway.vehicle
        if base.static_waypoint is not None:
            return base.goal_lane, ego.position[0] + 100, 20.0
        target = base.anchor
        home, current, last = int(target.lane_index[2]), int(ego.lane_index[2]), base.env_config['lanes_count'] - 1
        x, goal_x = ego.position[0] - target.position[0], base.goal_position[0] - target.position[0]
        lane, aim = base.goal_lane, goal_x
        if base.goal_lane == home:
            direction = np.sign(goal_x)
            if direction * x < BESIDE - 2 and not (direction * x > 5 and current == home):
                sides = [side for side in (home - 1, home + 1) if 0 <= side <= last]
                nearest = min(sides, key=lambda side: abs(side - current))
                lane = home + self.prefer if home + self.prefer in sides else nearest
                if abs(lane - current) == 2 and abs(x) < BESIDE:  # The target is between ego and that lane.
                    lane = nearest
        elif (current - home) * (base.goal_lane - home) < 0:  # On the wrong side of the target.
            if self.end == 0:
                self.end = self.prefer or (1 if x >= 0 else -1)
            aim = self.end * (BESIDE + 2)
            lane = home if self.end * x >= BESIDE - 2 else current
        elif current == home and abs(x) < BESIDE:
            aim = np.sign(x) * (BESIDE + 2)
        return lane, target.position[0] + aim, target.speed

    def action(self):
        base, ego = self.env.base, self.env.base.highway.vehicle
        if self.task is not self.env.current_task:
            self.task, self.end = self.env.current_task, 0
        self.decisions += 1
        if self.rng is not None and self.decisions % 40 == 1:  # Search: a new random style every 4 s.
            self.prefer, self.end = int(self.rng.integers(-1, 2)), 0
            self.seconds, self.margin = self.rng.uniform(0.4, 1.2), self.rng.uniform(2, 4)
        lane, x, speed = self.plan()
        requested, current = int(ego.target_lane_index[2]), int(ego.lane_index[2])
        settled = requested == current and abs(ego.position[1] - 4 * current) < 0.8
        desired = speed + np.clip(0.6 * (x - ego.position[0]), -15, 15)
        blocked = False
        for car in base.traffic:
            gap = car.position[0] - ego.position[0] - car.LENGTH
            if car.lane_index[2] in (current, requested) and -car.LENGTH < gap:
                limit = car.speed + (gap - 6) / (1.5 * self.seconds)
                blocked = blocked or (limit < desired and car.position[0] < x)
                desired = min(desired, limit)
            elif car.lane_index[2] == current and x < car.position[0] < ego.position[0]:
                blocked = True  # Braking would only push this car back too.
        if settled:
            step = current + int(np.sign(lane - current))
            low, high = sorted((x, ego.position[0]))
            # Do not change into a lane where another car still lies between ego and the goal.
            between = any(car.lane_index[2] == step and low + 5 < car.position[0] < high - 5 for car in base.traffic)
            if lane != current and not (between and base.static_waypoint is None):
                if self.lane_is_clear(step):
                    return LEFT if step < current else RIGHT
                beside = [car for car in base.traffic if car.lane_index[2] == step
                          and abs(car.position[0] - ego.position[0]) < 25]
                if beside:  # Make room: drop behind the car alongside, or get ahead of it.
                    car = min(beside, key=lambda car: abs(car.position[0] - ego.position[0]))
                    desired = min(desired, car.speed + (5 if self.prefer > 0 else -4))
            elif blocked and (not base.passing or self.margin < 3):
                for step in (current - 1, current + 1):  # Overtake whatever is in the way.
                    if 0 <= step < base.env_config['lanes_count'] and self.lane_is_clear(step):
                        return LEFT if step < current else RIGHT
        desired = float(np.clip(desired, 5, 25))
        wanted = ego.target_speeds[np.argmin(abs(ego.target_speeds - desired))]
        return FASTER if ego.target_speed < wanted - 0.1 else SLOWER if ego.target_speed > wanted + 0.1 else IDLE


def finishable(env, searches=SEARCHES, rng=None):
    """Can the scripted driver finish `env`'s current task within its time limit? `env` is used up: pass a copy.

    The six fixed styles first, then `searches` random ones (their seeds come from `rng`). Each try starts from the
    same moment, on its own copy. A failure does not prove the task impossible."""
    from copy import deepcopy
    rng = np.random.default_rng() if rng is None else rng
    decisions, outcomes = 0, []
    for attempt in range(len(STYLES) + searches):
        searching = attempt >= len(STYLES)
        trial = deepcopy(env)
        driver = Driver(trial, STYLES[0 if searching else attempt],
                        np.random.default_rng(int(rng.integers(2**63))) if searching else None)
        while True:
            _, _, ended, _, info = trial.step(driver.action())
            if info['is_success'] or ended:
                break
        decisions += driver.decisions
        outcomes.append('done' if info['is_success'] else 'crash' if info['is_collision'] else 'timeout')
        if outcomes[-1] == 'done':
            break
    return {'done': outcomes[-1] == 'done', 'outcomes': outcomes, 'decisions': decisions}


def first_task(env, seed, style, rng=None):
    env.reset(seed=seed)
    driver, draw = Driver(env, style, rng), env.draws[0]
    while True:
        _, _, ended, _, info = env.step(driver.action())
        if info['is_success'] or ended:
            return draw, info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--seed', type=int, default=200000)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results') / 'achievable.json')
    args = parser.parse_args()
    env, rows = make_env(), []
    for seed in range(args.seed, args.seed + args.episodes):
        outcomes = []
        for attempt in range(len(STYLES) + SEARCHES):
            searching = attempt >= len(STYLES)
            draw, info = first_task(env, seed, STYLES[0 if searching else attempt],
                                    np.random.default_rng([seed, attempt]) if searching else None)
            outcomes.append('done' if info['is_success'] else 'crash' if info['is_collision'] else 'timeout')
            if outcomes[-1] == 'done':
                break
        rows.append({'seed': seed, 'achieved': outcomes[-1] == 'done', 'outcomes': outcomes, **draw,
                     'task_seconds': info['completed_task']['task_seconds'] if info['completed_task'] else None})
    later = []
    for seed in range(args.seed, args.seed + args.episodes // 5):  # One style, until it fails or finishes 30 tasks.
        env.reset(seed=seed)
        driver, ended = Driver(env, STYLES[0]), False
        while not ended and env.task_index < 30:
            _, _, ended, _, info = env.step(driver.action())
        later.append({'seed': seed, 'completed': env.task_index, 'draws': list(env.draws),
                      'ending': 'crash' if info['is_collision'] else 'timeout' if info['is_timeout'] else 'stopped at 30'})
    env.close()
    tasks = sorted({row['slot'] for row in rows})
    used = [row['task_seconds'] / row['time_limit'] for row in rows if row['achieved']]
    result = {
        'first_tasks': len(rows), 'achieved': float(np.mean([row['achieved'] for row in rows])),
        'by_task': {task: [sum(r['achieved'] for r in rows if r['slot'] == task),
                           sum(r['slot'] == task for r in rows)] for task in tasks},
        'share_of_time_used': {str(q): float(np.percentile(used, q)) for q in (50, 90, 99)},
        'in_a_row': {'episodes': len(later), 'tasks': sum(r['completed'] for r in later),
                     'endings': dict(Counter(r['ending'] for r in later)),
                     'failed_tasks': dict(Counter(r['draws'][-1]['slot'] for r in later if r['ending'] != 'stopped at 30')),
                     'replaced': float(np.mean([d['slot'] != d['wanted_slot'] for r in later for d in r['draws']])),
                     'same_car': float(np.mean([d['same_car'] for r in later for d in r['draws'] if d['same_car'] is not None]))}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**result, 'rows': rows}, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=1))
    print('not achieved:', [(r['seed'], r['slot'], round(r['goal_distance'])) for r in rows if not r['achieved']])
    print('needed a search:', sum(r['achieved'] and len(r['outcomes']) > len(STYLES) for r in rows))


if __name__ == '__main__':
    main()
