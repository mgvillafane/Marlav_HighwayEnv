"""Evaluation only: ego starts behind all the traffic and has to overtake every car, one PASS after another.

    python -B -m traffic_tasks.overtake_all MODEL.zip --episodes 300 --seed 61000 --output result.json

The target is the nearest car still to overtake that can be passed, on a random free side. If the places beside every such
car are taken, ego gets a STATIC point 60-90 m ahead and then the choice is made again. A car counts as overtaken when its
PASS is finished, or when ego gets 15 m ahead of it during another task. The episode succeeds when every car has been
overtaken; it fails with a crash, when a task runs out of time, or after 300 s.

In training goals were at most 70 m away, but here the next car can be farther. Its PASS then starts over (clock and
starting point) once the goal is within 70 m, so the overtake itself looks as in training. --no-restart leaves that out.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from traffic_tasks.environment import TrafficManeuverEnv, TrafficSequenceEnv, load_configuration, time_limit
from traffic_tasks.evaluate import crashed_into


MAX_SECONDS = 300
TRAINED_DISTANCE = 70.0


class BehindTrafficEnv(TrafficManeuverEnv):
    def _start_x(self):
        return min(car.position[0] for car in self.traffic) - self.highway.np_random.uniform(20, 40)


class OvertakeAllEnv(TrafficSequenceEnv):
    maneuver_env_class = BehindTrafficEnv
    restart_near = True

    def reset(self, *, seed=None, options=None):
        self.overtaken = set()  # Once overtaken, a car stays overtaken.
        return super().reset(seed=seed, options=options)

    @property
    def remaining(self):
        return [car for car in self.base.traffic if car not in self.overtaken]

    @property
    def all_overtaken(self):
        return not self.remaining

    def _mark(self, cars):
        ahead, clearance = self.base.highway.vehicle.position[0], self.base.goal_config['pass_task']['clearance']
        self.overtaken.update(car for car in cars if ahead - car.position[0] >= clearance - 1e-6)

    def step(self, action):
        obs, reward, ended, truncated, info = super().step(action)
        # The current target only counts once its PASS is finished, which _choose sees.
        target = self.base.anchor if self.current_task.is_pass else None
        self._mark(car for car in self.remaining if car is not target)
        if (self.restart_near and not ended and self.current_task.is_pass
                and self.distance <= TRAINED_DISTANCE < self.draws[-1]['goal_distance']):
            self.base.episode_origin = np.array([self.base.highway.vehicle.position[0], 0.0])
            self.task_started_at = float(self.base.highway.time)
            self.timeout = time_limit(self.base.scenario, self.distance)
            self.draws[-1].update(first_distance=self.draws[-1]['goal_distance'], goal_distance=self.distance,
                                  time_limit=self.timeout)
            obs = self._observation()
        return obs, reward, ended, truncated, info

    def _choose(self):
        self._mark(self.remaining)
        ego, open_road = self.base.highway.vehicle, self.base.open_road()
        for car in sorted(self.remaining, key=lambda car: car.position[0] - ego.position[0]):
            sides = [slot for slot in ('pass_left', 'pass_right') if self.base.can_host(car, slot, open_road)]
            if sides:
                slot = sides[int(self.target_rng.integers(len(sides)))]
                return slot, slot, car
        return 'pass', 'static', None


def make_overtake_env(restart_near=True, **kwargs):
    configuration = load_configuration()
    # Overtaken cars must not come back in front of ego, and a car that drove on is still a target.
    configuration['goal_config']['traffic_scenario'].update(recycle_distance=float('inf'),
                                                            target_max_distance=float('inf'))
    env = OvertakeAllEnv(configuration, **kwargs)
    env.restart_near = restart_near
    return env


def drive(env, seed, act):
    """One episode; `act` maps an observation to an action."""
    obs, _ = env.reset(seed=seed)
    ego, ended, violations = env.base.highway.vehicle, False, 0
    if any(car.position[0] <= ego.position[0] for car in env.base.traffic):
        raise RuntimeError('Ego must start behind every car.')
    while not (ended or env.all_overtaken or env.base.highway.time >= MAX_SECONDS):
        obs, _, ended, _, info = env.step(act(obs))
        violations += info['is_route_violation']
    success = env.all_overtaken and not ended
    finished = [draw['slot'] for draw in env.history]
    return {'seed': seed, 'cars': len(env.base.traffic), 'overtaken': len(env.overtaken), 'success': success,
            'collision': ended and info['is_collision'], 'timeout': not success and not info['is_collision'],
            'hit': crashed_into(env) if ended and info['is_collision'] else None, 'violations': violations,
            'passes': sum(slot.startswith('pass') for slot in finished), 'static': finished.count('static'),
            'last_task': None if success else env.current_task.slot, 'seconds': float(env.base.highway.time)}


def summarize(rows):
    def mean(key, rows=rows):
        return float(np.mean([row[key] for row in rows]))

    return {'episodes': len(rows), 'all_overtaken': mean('success'),
            'cars_overtaken': sum(row['overtaken'] for row in rows) / sum(row['cars'] for row in rows),
            'collision': mean('collision'), 'timeout': mean('timeout'), 'violations_per_episode': mean('violations'),
            'passes_per_episode': mean('passes'), 'static_per_episode': mean('static'),
            'seconds_when_successful': float(np.mean([row['seconds'] for row in rows if row['success']] or [np.nan])),
            'by_cars': {str(cars): {'episodes': len(group), 'all_overtaken': mean('success', group),
                                    'collision': mean('collision', group), 'timeout': mean('timeout', group)}
                        for cars in sorted({row['cars'] for row in rows})
                        for group in [[row for row in rows if row['cars'] == cars]]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path)
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--seed', type=int, default=61000)
    parser.add_argument('--sampled', action='store_true', help='Draw actions from the policy, as in training.')
    parser.add_argument('--no-restart', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    set_random_seed(args.seed)
    model, env = PPO.load(args.model, device='cpu'), make_overtake_env(not args.no_restart)
    try:
        rows = [drive(env, seed, lambda obs: int(model.predict(obs, deterministic=not args.sampled)[0]))
                for seed in range(args.seed, args.seed + args.episodes)]
    finally:
        env.close()
    summary = summarize(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'model': args.model.as_posix(), 'deterministic': not args.sampled,
                                           'restart_near': not args.no_restart,
                                           'summary': summary, 'rows': rows}, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
