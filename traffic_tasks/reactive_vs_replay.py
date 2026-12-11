"""Evaluation only: the same model and starts, with traffic that reacts and with traffic that ignores ego.
    python -B -m traffic_tasks.reactive_vs_replay MODEL.zip --episodes 300 --seed 60000 --output result.json
Reactive: every traffic car follows IDM and MOBIL, as in training, so it brakes for ego and avoids it.
Replay: every traffic car still follows IDM and MOBIL among the other traffic cars, but no longer sees ego. That is what
a recording made without ego would do: it drives its own path whatever ego does. Each run stops after --tasks tasks.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from stable_baselines3 import PPO

from traffic_tasks.environment import make_env


def ignore_ego(env):
    """Every traffic car still reacts to the other traffic cars, but no longer sees ego."""
    ego = env.base.highway.vehicle
    for car in env.base.traffic:
        def act(action=None, car=car, original=car.act):
            everyone = car.road.vehicles
            car.road.vehicles = [other for other in everyone if other is not ego]
            try:
                original(action)
            finally:
                car.road.vehicles = everyone
        car.act = act


def run(seed, model_path, tasks, deterministic=True):
    model, out = PPO.load(model_path, device='cpu'), {'seed': seed}
    for traffic in ('reactive', 'replay'):
        env = make_env()
        obs, _ = env.reset(seed=seed)
        if traffic == 'replay':
            ignore_ego(env)
        ego, ended, info = env.base.highway.vehicle, False, {}
        while not ended and env.task_index < tasks:
            obs, _, ended, _, info = env.step(int(model.predict(obs, deterministic=deterministic)[0]))
        crash = bool(ended and info.get('is_collision'))
        hit = [car for car in env.base.traffic if car.crashed]
        out[traffic] = {'tasks': env.task_index, 'seconds': float(env.base.highway.time), 'crash': crash,
                        'timeout': bool(ended and not crash), 'cars': len(env.base.traffic),
                        # The car that hit ego was behind it: in a replay that car never brakes for ego.
                        'hit_from_behind': bool(crash and hit and all(car.position[0] < ego.position[0] for car in hit))}
        env.close()
    return out


def summary(rows, traffic):
    values = [row[traffic] for row in rows]
    count = len(values)
    return {'runs': count, 'tasks_per_run': sum(v['tasks'] for v in values) / count,
            'crash_share': sum(v['crash'] for v in values) / count, 'crashes': sum(v['crash'] for v in values),
            'hit_from_behind': sum(v['hit_from_behind'] for v in values), 'timeouts': sum(v['timeout'] for v in values),
            'all_tasks_done': sum(not v['crash'] and not v['timeout'] for v in values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--seed', type=int, default=60000)
    parser.add_argument('--tasks', type=int, default=10)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    seeds = range(args.seed, args.seed + args.episodes)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(partial(run, model_path=args.model, tasks=args.tasks), seeds))
    result = {'model': str(args.model), 'seed': args.seed, 'tasks_per_run_limit': args.tasks,
              'reactive': summary(rows, 'reactive'), 'replay': summary(rows, 'replay'), 'runs': rows}
    for traffic in ('reactive', 'replay'):
        print(traffic, {k: round(v, 3) for k, v in result[traffic].items()})
    if args.output:
        args.output.write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
