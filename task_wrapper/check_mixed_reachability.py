"""Native-action witnesses for dynamic -> fixed waypoint -> dynamic transitions.

Diagnostic controllers only: neither controller supplies actions during PPO training.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from task_wrapper.check_task_reachability import FeasibilityDriver, place_initial_state
from task_wrapper.experiment import make_sequence_env
from task_wrapper.mixed_goals import StaticWaypointTask
from task_wrapper.task_distribution import TASKS


class StaticWaypointDriver:
    def __init__(self, env):
        self.lane = env.base.goal_lane
        self.slow_crossing = False

    def action(self, env):
        ego, anchor = env.base.highway.vehicle, env.base.anchor
        lead = ego.position[0] - anchor.position[0]
        requested = int(ego.target_lane_index[2])
        across = abs(ego.position[1] - 4 * self.lane)
        crosses_traffic = min(requested, self.lane) <= 1 <= max(requested, self.lane) and across > 0.35
        if crosses_traffic and abs(lead) < 12:
            self.slow_crossing = True
        safe_to_change = not self.slow_crossing or lead < -12
        speed = 5.0 if self.slow_crossing and not safe_to_change else anchor.speed
        # Native FASTER/SLOWER quantize the current speed, so prioritizing exact
        # target-speed equality can alternate forever between neighboring actions.
        if safe_to_change and abs(ego.position[1] - 4 * requested) < 0.35:
            if requested > self.lane:
                return 0
            if requested < self.lane:
                return 2
        grid = ego.target_speeds
        desired = float(grid[np.argmin(abs(grid - speed))])
        if ego.target_speed < desired - 0.1:
            return 3
        if ego.target_speed > desired + 0.1:
            return 4
        return 1


def verify(configuration):
    config = deepcopy(configuration)
    settings = config['goal_config']['task_distribution']
    settings['tasks_per_episode'] = 2
    env = make_sequence_env(config)
    rows = []
    try:
        for previous_index, previous in enumerate(TASKS):
            for following_index, following in enumerate(TASKS):
                for speed in config['env_config']['traffic_speed_range']:
                    env.reset(seed=7)
                    place_initial_state(env, previous, 'back', speed, fast_pass=True)
                    lane = (previous_index + following_index) % 3
                    distance = settings['static_waypoint']['distance_range'][(previous_index + following_index) % 2]
                    env.waypoint_rng = Mock()
                    env.waypoint_rng.integers.return_value = lane
                    env.waypoint_rng.uniform.return_value = distance
                    env._activate(StaticWaypointTask())
                    env.draws = [{'task_index': 0, 'slot': 'static', 'car_id': None,
                        'started_at': 0.0, 'deadline': env.timeout, 'goal_type': 'static',
                        'goal_position_at_activation': env.base.goal_position.tolist()}]
                    env.task_rng = Mock()
                    env.task_rng.random.return_value = 1.0
                    env.task_rng.integers.return_value = TASKS.index(following)
                    driver = StaticWaypointDriver(env)
                    road, ego, target = env.base.highway.road, env.base.highway.vehicle, env.base.anchor
                    done = False
                    while not done:
                        _, _, terminated, truncated, info = env.step(driver.action(env))
                        done = terminated or truncated
                        assert road is env.base.highway.road and ego is env.base.highway.vehicle and target is env.base.anchor
                        if info['task_completed'] and not done:
                            driver = FeasibilityDriver(env, int(ego.lane_index[2]), ego.position[0] - target.position[0], following)
                    rows.append({'previous': previous, 'static_lane': lane, 'static_distance': distance,
                        'next': following, 'traffic_speed': speed, 'success': info['is_success'],
                        'completed_tasks': info['completed_tasks'], 'collision': info['is_collision'],
                        'timeout': info['is_timeout'], 'route_violation': info['is_route_violation'],
                        'task_seconds': [event['task_seconds'] for event in info['task_history']]})
    finally:
        env.close()
    return {'passed': all(row['success'] for row in rows), 'scenarios': len(rows),
            'scope': 'All 36 dynamic task pairs through a static waypoint, at both traffic speed endpoints; '
                     'static lanes and distance endpoints rotated across cases. Initial fixtures only are positioned. '
                     'This establishes feasibility only for the tested states, not every policy-reachable state.',
            'cases': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-metadata', type=Path, default=Path('task_wrapper/models/ppo_random6_scratch_seed7_4m_best.json'))
    parser.add_argument('--settings', type=Path, default=Path('task_wrapper/mixed_tasks.json'))
    parser.add_argument('--output', type=Path, default=Path('task_wrapper/results/mixed_reachability.json'))
    args = parser.parse_args()
    config = json.loads(args.source_metadata.read_text(encoding='utf-8-sig'))['environment']
    config['goal_config']['task_distribution'] = json.loads(args.settings.read_text(encoding='utf-8-sig'))
    result = verify(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'cases'}), flush=True)
    for row in result['cases']:
        if not row['success']:
            print(json.dumps(row), flush=True)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
