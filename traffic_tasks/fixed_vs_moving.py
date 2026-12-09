"""Evaluation only: can a fixed point on the road replace the moving goal "in front of car A"?

    python -B -m traffic_tasks.fixed_vs_moving MODEL.zip --episodes 200 --seed 63000 --output result.json

Same model, same starts, same car A, whose FRONT place starts 20-70 m ahead of ego. Only the goal differs:
- moving: FRONT of car A, which moves with the car;
- fixed T: a STATIC point where that place will be in T seconds if car A keeps its speed (T = 0: where it is now).
When the goal is reached, ego counts as in front if it is in car A's lane and ahead of it. That is easier than the FRONT
task, which needs 15-25 m ahead, held for 0.5 s at a similar speed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from task_wrapper.mixed_goals import StaticWaypointTask
from traffic_tasks.environment import TrafficSequenceEnv, load_configuration


class FixedOrMovingEnv(TrafficSequenceEnv):
    seconds_ahead = None  # None: the moving goal.

    def _choose(self):
        base = self.base
        open_road, ego = base.open_road(), base.highway.vehicle
        cars = [car for car in base.traffic if base.can_host(car, 'front', open_road)
                and 20 <= base.goal_place(car, 'front')[1] - ego.position[0] <= 70]
        self.car = cars[int(self.target_rng.integers(len(cars)))] if cars else None
        return 'front', 'front' if cars else 'static', self.car

    def _draw(self):
        super()._draw()
        if self.car is None or self.seconds_ahead is None:
            return
        base = self.base
        point, lane, timeout = base.goal_position.copy(), base.slot_lane_index, self.timeout
        point[0] += self.seconds_ahead * self.car.speed
        self._activate(StaticWaypointTask())
        base.static_waypoint, base.static_lane_index = point, lane
        base._update_goal()
        self.timeout, self.distance = timeout, base.distance_to_goal()
        self.draws[-1].update(slot='static', goal_type='static', goal_distance=self.distance,
                              goal_position_at_activation=base.goal_position.tolist())


def make_fixed_env(seconds_ahead, **kwargs):
    env = FixedOrMovingEnv(load_configuration(), **kwargs)
    env.seconds_ahead = seconds_ahead
    return env


def drive(env, seed, act, each=lambda: None):
    obs, _ = env.reset(seed=seed)
    if env.car is None:
        return None
    ego, car, result = env.base.highway.vehicle, env.car, None
    each()
    while result is None:
        obs, _, ended, _, info = env.step(act(obs))
        if info['is_collision']:
            result = 'crash'
        elif ended:
            result = 'timeout'
        elif info['is_success']:
            result = 'reached'
        elif info['is_route_violation'] and env.seconds_ahead is not None:
            result = 'missed'
        if result is None:
            each()
    ahead = float(ego.position[0] - car.position[0])
    same_lane = ego.lane_index[2] == car.lane_index[2]
    return {'seed': seed, 'result': result, 'ahead': ahead, 'same_lane': bool(same_lane),
            'in_front': bool(result == 'reached' and same_lane and ahead > 0), 'seconds': float(env.base.highway.time)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--seed', type=int, default=63000)
    parser.add_argument('--sampled', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    model, results = PPO.load(args.model, device='cpu'), {}
    for seconds_ahead in (None, 0, 2, 4, 6, 8, 10, 12):
        set_random_seed(args.seed)
        env, rows, seed = make_fixed_env(seconds_ahead), [], args.seed
        while len(rows) < args.episodes:
            row = drive(env, seed, lambda obs: int(model.predict(obs, deterministic=not args.sampled)[0]))
            rows += [] if row is None else [row]
            seed += 1
        env.close()
        summary = {'in_front': float(np.mean([row['in_front'] for row in rows])),
                   **{key: float(np.mean([row['result'] == key for row in rows]))
                      for key in ('reached', 'missed', 'crash', 'timeout')}}
        name = 'moving' if seconds_ahead is None else f'fixed_{seconds_ahead}s'
        results[name] = {'summary': summary, 'rows': rows}
        print(name, json.dumps(summary), flush=True)
    if args.output:
        args.output.write_text(json.dumps({'model': args.model.as_posix(), 'first_seed': args.seed,
                                           'deterministic': not args.sampled, 'goals': results}, indent=1) + '\n',
                               encoding='utf-8')


if __name__ == '__main__':
    main()
