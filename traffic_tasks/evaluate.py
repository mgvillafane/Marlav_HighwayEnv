"""Drive a checkpoint until a crash or a timeout, stopping the count after --max-tasks. Deterministic actions unless
--sampled, which draws them from the policy as in training:

    python -B -m traffic_tasks.evaluate MODEL.zip --episodes 300 --seed 60000 --output result.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from traffic_tasks.environment import make_env


def crashed_into(env):
    """Which car ego hit: the target or another one."""
    ego = env.base.highway.vehicle
    hit = min((car for car in env.base.traffic if car.crashed), default=None,
              key=lambda car: np.linalg.norm(car.position - ego.position))
    if hit is None:
        return None
    return 'target' if hit is env.base.anchor and env.current_task.slot != 'static' else 'other car'


def evaluate(model, *, episodes=50, seed=10000, max_tasks=10, deterministic=True, scenario=None):
    rows, attempts, env = [], [], make_env(scenario=scenario)
    try:
        for episode in range(seed, seed + episodes):
            obs, _ = env.reset(seed=episode)
            ended, violations = False, 0
            while not ended and env.task_index < max_tasks:
                obs, _, ended, _, info = env.step(int(model.predict(obs, deterministic=deterministic)[0]))
                violations += info['is_route_violation']
            rows.append({'seed': episode, 'cars': len(env.base.traffic), 'completed': env.task_index,
                         'collision': ended and info['is_collision'], 'timeout': ended and info['is_timeout'],
                         'violations': violations, 'seconds': float(env.base.highway.time),
                         'hit': crashed_into(env) if ended and info['is_collision'] else None})
            previous = None
            for number, draw in enumerate(env.draws[:env.task_index + ended]):
                done = number < env.task_index
                attempts.append({**draw, 'seed': episode, 'previous_slot': previous, 'done': done,
                                 'collision': not done and info['is_collision'],
                                 'seconds': env.history[number]['task_seconds'] if done else None})
                previous = draw['slot']
    finally:
        env.close()

    def split(key):
        groups = {}
        for value in sorted({a[key] for a in attempts}, key=str):
            chosen = [a for a in attempts if a[key] == value]
            groups[str(value)] = {'attempts': len(chosen), 'done': float(np.mean([a['done'] for a in chosen])),
                                  'collision': float(np.mean([a['collision'] for a in chosen]))}
        return groups

    return {'first_seed': seed, 'episodes': episodes, 'max_tasks': max_tasks, 'deterministic': deterministic, 'summary': {
                'tasks_done': float(np.mean([a['done'] for a in attempts])),  # Share of attempted tasks.
                'tasks_per_episode': float(np.mean([r['completed'] for r in rows])),
                'six_in_a_row': float(np.mean([r['completed'] >= 6 for r in rows])),
                'collision': float(np.mean([r['collision'] for r in rows])),
                'timeout': float(np.mean([r['timeout'] for r in rows])),
                'violations_per_episode': float(np.mean([r['violations'] for r in rows]))},
            'by_task': split('slot'), 'by_cars': split('cars'), 'by_same_car': split('same_car'),
            'hit': {str(k): sum(r['hit'] == k for r in rows) for k in ('target', 'other car')},
            'rows': rows, 'attempts': attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--max-tasks', type=int, default=30)
    parser.add_argument('--sampled', action='store_true')
    parser.add_argument('--scenario', type=json.loads, help='JSON with scenario settings to change, e.g. {"cars": [8, 8]}.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    set_random_seed(args.seed)
    result = evaluate(PPO.load(args.model, device='cpu'), deterministic=not args.sampled,
                      episodes=args.episodes, seed=args.seed, max_tasks=args.max_tasks, scenario=args.scenario)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'model': args.model.as_posix(), **result}, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key not in ('rows', 'attempts')}, indent=1))


if __name__ == '__main__':
    main()
