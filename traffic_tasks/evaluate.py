"""Test a checkpoint, deterministic actions:  python -B -m traffic_tasks.evaluate MODEL.zip --episodes 300 --seed 60000"""
import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from traffic_tasks.environment import make_env


def evaluate(model, *, episodes=100, seed=10000):
    rows, attempts, env = [], [], make_env()
    try:
        for episode in range(seed, seed + episodes):
            obs, _ = env.reset(seed=episode)
            done = False
            while not done:
                obs, _, terminated, truncated, info = env.step(int(model.predict(obs, deterministic=True)[0]))
                done = terminated or truncated
            rows.append({'seed': episode, 'cars': len(env.base.traffic), 'completed': info['completed_tasks'],
                         'success': info['is_success'], 'collision': info['is_collision'],
                         'timeout': info['is_timeout'], 'route_violation': info['is_route_violation'],
                         'target_lost': info['is_anchor_lost']})
            previous = None
            for draw in info['sampled_tasks']:
                finished = draw['task_index'] < info['completed_tasks']
                attempts.append({**draw, 'seed': episode, 'previous_slot': previous, 'success': finished,
                                 'collision': bool(not finished and info['is_collision'])})
                previous = draw['slot']
    finally:
        env.close()

    def group(items):
        return {'n': len(items), 'success': float(np.mean([x['success'] for x in items])),
                'collision': float(np.mean([x['collision'] for x in items]))}

    def split(items, key):
        return {str(value): group([x for x in items if x[key] == value])
                for value in sorted({x[key] for x in items}, key=str)}

    summary = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key not in ('seed', 'cars')}
    dynamic = [x for x in attempts if x['same_car'] is not None]
    return {'first_seed': seed, 'episodes': episodes, 'summary': summary,
            'by_cars': split(rows, 'cars'), 'by_task': split(attempts, 'slot'),
            'by_task_number': split(attempts, 'task_index'),
            'by_same_car': split(dynamic, 'same_car') if dynamic else {},
            'task_replaced': float(np.mean([x['slot'] != x['wanted_slot'] for x in attempts])),
            'rows': rows, 'attempts': attempts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = evaluate(PPO.load(args.model, device='cpu'), episodes=args.episodes, seed=args.seed)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'model': str(args.model), **result}, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key not in ('rows', 'attempts')}, indent=1))


if __name__ == '__main__':
    main()
