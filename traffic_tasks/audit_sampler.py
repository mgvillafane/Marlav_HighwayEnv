"""Is the training scenario valid and unbiased? Run after any change to the traffic, the start or the task draw.

    python -B -m traffic_tasks.audit_sampler --output traffic_tasks/results/sampler_audit.json

Four checks, none of which trains or uses a policy, and none of which uses a test seed:

1. First tasks (--resets resets): the task shares against 20% STATIC and 80/6 for each relative task; ego's lane,
   speed and place among the cars (for each number of cars, every place should be equally likely); scene redraws.
2. Later tasks: a scripted driver (style 0) drives --episodes episodes for up to --tasks tasks, so the draws do not
   depend on any policy. The task shares again, how often a drawn task had to be owed, and what was still owed
   when the episode ended.
3. Can the tasks be finished? Every --recheck-every-th draw of check 2 is tried again by the scripted driver with
   new random searches (--recheck-searches). A task that the sampler's own check passed but this one cannot finish
   is counted. The sampler's check and this one are both lower bounds on what is possible.
4. Speed: decisions per second of the scripted driver with the feasibility check on and off.

A share is flagged when its target lies outside the 95% Wilson interval of the measured share.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np

from task_wrapper.task_distribution import TASKS
from traffic_tasks.check_achievable import STYLES, Driver, finishable
from traffic_tasks.environment import make_env

SEEDS = {'first': 700000, 'later': 710000, 'speed': 720000}  # Unused elsewhere; not for training or tests.


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n))


def shares(slots, static_probability):
    counts, n = Counter(slots), len(slots)
    rows = {}
    for task in ('static', *TASKS):
        target = static_probability if task == 'static' else (1 - static_probability) / len(TASKS)
        low, high = wilson(counts[task], n)
        rows[task] = {'share': counts[task] / n, 'target': target, 'interval': [low, high],
                      'flag': not low <= target <= high}
    return rows


def chi_square_p(observed):
    """p-value of a chi-square test against equal counts (Wilson-Hilferty approximation; no scipy needed)."""
    observed = np.asarray(observed, dtype=float)
    expected = observed.sum() / len(observed)
    statistic, df = float(((observed - expected) ** 2 / expected).sum()), len(observed) - 1
    z = ((statistic / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return statistic, 0.5 * math.erfc(z / math.sqrt(2))


def first_tasks(env, resets):
    slots, lanes, speeds, places, redraws = [], Counter(), Counter(), {}, 0
    for seed in range(SEEDS['first'], SEEDS['first'] + resets):
        env.reset(seed=seed)
        base, ego = env.base, env.base.highway.vehicle
        slots.append(env.draws[0]['slot'])
        lanes[int(ego.lane_index[2])] += 1
        speeds[float(ego.speed)] += 1
        place = sum(car.position[0] < ego.position[0] for car in base.traffic)
        places.setdefault(len(base.traffic), Counter())[place] += 1
        redraws += env.scene_redraws
    place_tests = {}
    for cars, counter in sorted(places.items()):
        observed = [counter[i] for i in range(cars + 1)]
        statistic, p = chi_square_p(observed)
        place_tests[cars] = {'counts': observed, 'chi_square': statistic, 'p': p}
    return {'resets': resets, 'shares': shares(slots, env.static_probability),
            'ego_lane': dict(sorted(lanes.items())), 'ego_speed': {str(k): v for k, v in sorted(speeds.items())},
            'ego_place_among_cars': place_tests, 'scene_redraws_per_reset': redraws / resets}


def later_tasks(env, episodes, tasks, recheck_every, recheck_searches):
    later, owed_draws, unpaid, same, checks, check_decisions, rows = [], 0, Counter(), [], 0, 0, []
    recheck = {'tried': 0, 'not_finished': 0, 'failures': []}
    rng, count = np.random.default_rng(SEEDS['later']), 0
    for seed in range(SEEDS['later'], SEEDS['later'] + episodes):
        env.reset(seed=seed)
        driver, ended, seen = Driver(env, STYLES[0]), False, 1
        while True:
            while len(env.draws) > seen:  # A new draw: recheck some of them from this moment.
                draw = env.draws[seen]
                later.append(draw['slot'])
                owed_draws += draw['wanted_slot'] != draw['slot'] or bool(draw['owed_after'])
                if draw['same_car'] is not None:
                    same.append(draw['same_car'])
                count += 1
                if count % recheck_every == 0:
                    copy = deepcopy(env)
                    copy._is_check_copy = True
                    result = finishable(copy, recheck_searches, rng)
                    recheck['tried'] += 1
                    if not result['done']:
                        recheck['not_finished'] += 1
                        recheck['failures'].append({'seed': seed, 'task_index': seen, 'slot': draw['slot'],
                                                    'goal_distance': draw['goal_distance'], 'cars': draw['cars']})
                seen += 1
            if ended or env.task_index >= tasks:
                break
            _, _, ended, _, info = env.step(driver.action())
        unpaid.update(env.owed)
        checks += env.feasibility_checks
        check_decisions += env.check_decisions
    return {'episodes': episodes, 'draws': len(later), 'shares': shares(later, env.static_probability),
            'draws_with_a_debt_open': owed_draws / max(1, len(later)),
            'owed_when_episodes_ended': dict(unpaid), 'same_car': float(np.mean(same)),
            'feasibility_checks_per_draw': checks / max(1, len(later)),
            'check_decisions_per_draw': check_decisions / max(1, len(later)), 'recheck': recheck}


def speed(episodes, check):
    env = make_env(scenario={'check_feasible': check})
    decisions, started = 0, time.perf_counter()
    for seed in range(SEEDS['speed'], SEEDS['speed'] + episodes):
        env.reset(seed=seed)
        driver, ended = Driver(env, STYLES[0]), False
        while not ended and env.task_index < 10:
            _, _, ended, _, _ = env.step(driver.action())
            decisions += 1
    env.close()
    return decisions / (time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--resets', type=int, default=20000)
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--tasks', type=int, default=20)
    parser.add_argument('--recheck-every', type=int, default=4)
    parser.add_argument('--recheck-searches', type=int, default=60)
    parser.add_argument('--speed-episodes', type=int, default=30)
    parser.add_argument('--scenario', type=json.loads, help='JSON with scenario settings to change, e.g. the old sampler.')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results') / 'sampler_audit.json')
    args = parser.parse_args()
    env = make_env(scenario=args.scenario)
    result = {'scenario': env.base.scenario,
              'first_tasks': first_tasks(env, args.resets),
              'later_tasks': later_tasks(env, args.episodes, args.tasks, args.recheck_every, args.recheck_searches)}
    env.close()
    if args.speed_episodes:
        result['decisions_per_second'] = {'check_on': speed(args.speed_episodes, True),
                                          'check_off': speed(args.speed_episodes, False)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    for part in ('first_tasks', 'later_tasks'):
        print(part, {task: f"{row['share']:.3f}{' FLAG' if row['flag'] else ''}"
                     for task, row in result[part]['shares'].items()})
    print('ego place among cars, p by number of cars:',
          {cars: round(test['p'], 3) for cars, test in result['first_tasks']['ego_place_among_cars'].items()})
    later = result['later_tasks']
    print(f"debt open on {later['draws_with_a_debt_open']:.1%} of later draws; owed at episode end: "
          f"{later['owed_when_episodes_ended']}; recheck not finished: "
          f"{later['recheck']['not_finished']} of {later['recheck']['tried']}")
    if 'decisions_per_second' in result:
        print('decisions per second:', {k: round(v) for k, v in result['decisions_per_second'].items()})


if __name__ == '__main__':
    main()
