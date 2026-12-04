"""Simulator witnesses for task-to-task feasibility; never used to drive PPO training."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from task_wrapper import RelativeTask
from task_wrapper.demo import ROOT
from task_wrapper.experiment import make_sequence_env
from task_wrapper.task_distribution import TASKS


def task_pose(task, configuration):
    goal = configuration['goal_config']
    lane = 0 if task in ('left', 'pass_left') else 2 if task in ('right', 'pass_right') else 1
    lead = goal['slot_offsets']['front'] if task == 'front' else -goal['slot_offsets']['back'] if task == 'back' else 20.0 if task.startswith('pass_') else 0.0
    return lane, lead


def place_initial_state(env, previous, following, traffic_speed, *, edge=0.0, fast_pass=False):
    """Place only the initial test fixture. All later motion uses native actions."""
    base, ego = env.base, env.base.highway.vehicle
    lane, lead = task_pose(previous, env.configuration)
    base.anchor.speed = base.anchor.target_speed = float(traffic_speed)
    ego.position = np.array([base.anchor.position[0] + lead + edge, 4.0 * lane])
    ego.heading = 0.0
    speed = 25.0 if fast_pass and previous.startswith('pass_') else traffic_speed
    ego.speed = ego.target_speed = float(speed)
    ego.speed_index = ego.speed_to_index(speed)
    ego.on_state_update()
    ego.target_lane_index = ego.lane_index
    env._activate(RelativeTask(1, following))
    env.draws = [{'task_index': 0, 'slot': following, 'car_id': 1,
                  'started_at': float(base.highway.time), 'deadline': float(base.highway.time) + env.timeout}]
    return lane, lead + edge


class FeasibilityDriver:
    """Construct a safe lane/relative-position path using the five ordinary actions."""
    def __init__(self, env, initial_lane, initial_lead, task):
        lane, lead = task_pose(task, env.configuration)
        if lane == 1 and initial_lane == 1 and initial_lead * lead < 0:
            self.waypoints = [(0, initial_lead), (0, lead), (1, lead)]
        elif lane == 1:
            self.waypoints = [(initial_lane, lead), (1, lead)]
        elif initial_lane == 1:
            self.waypoints = [(lane, initial_lead), (lane, lead)]
        elif initial_lane != lane:
            crossing = initial_lead if abs(initial_lead) >= 12 else 15.0
            self.waypoints = [(initial_lane, crossing), (lane, crossing), (lane, lead)]
        else:
            self.waypoints = [(lane, lead)]
        self.index = 0

    def action(self, env):
        ego, anchor = env.base.highway.vehicle, env.base.anchor
        lead = ego.position[0] - anchor.position[0]
        lane, desired_lead = self.waypoints[self.index]
        if (self.index < len(self.waypoints) - 1 and abs(ego.position[1] - 4.0 * lane) < 0.35
                and abs(lead - desired_lead) < 2.5 and abs(ego.speed - anchor.speed) < 1.5):
            self.index += 1
            lane, desired_lead = self.waypoints[self.index]
        desired_speed = float(np.clip(anchor.speed + 0.65 * (desired_lead - lead), 5, 25))
        grid = ego.target_speeds
        desired_speed = float(grid[np.argmin(abs(grid - desired_speed))])
        if ego.target_speed < desired_speed - 0.1:
            return 3  # FASTER
        if ego.target_speed > desired_speed + 0.1:
            return 4  # SLOWER
        requested = int(ego.target_lane_index[2])
        if abs(ego.position[1] - 4.0 * requested) < 0.35:
            if requested > lane:
                return 0
            if requested < lane:
                return 2
        return 1


def verify(configuration, *, boundary_cases=True):
    """Exercise all 36 directed pairs at both traffic-speed endpoints."""
    rows = []
    config = deepcopy(configuration)
    config['goal_config']['task_distribution']['tasks_per_episode'] = 1
    env = make_sequence_env(config)
    try:
        speeds = sorted(set(config['env_config']['traffic_speed_range']))
        for previous in TASKS:
            for following in TASKS:
                for speed in speeds:
                    for edge in ((-4.9, 0.0, 4.9) if boundary_cases else (0.0,)):
                        env.reset(seed=7)
                        initial_lane, initial_lead = place_initial_state(env, previous, following, speed,
                                                                        edge=edge, fast_pass=True)
                        driver = FeasibilityDriver(env, initial_lane, initial_lead, following)
                        actions, done = [], False
                        road, anchor = env.base.highway.road, env.base.anchor
                        while not done:
                            action = driver.action(env)
                            actions.append(action)
                            _, _, terminated, truncated, info = env.step(action)
                            assert env.base.highway.road is road and env.base.anchor is anchor
                            done = terminated or truncated
                        rows.append({'previous': previous, 'next': following, 'traffic_speed': speed,
                                     'initial_lead_offset': edge, 'success': info['is_success'],
                                     'seconds': float(env.base.highway.time), 'actions': actions,
                                     'collision': info['is_collision'], 'timeout': info['is_timeout'],
                                     'route_violation': info.get('is_route_violation', False)})
    finally:
        env.close()
    return {'passed': all(row['success'] for row in rows), 'directed_task_pairs': 36,
            'scenarios': len(rows), 'max_seconds': max(row['seconds'] for row in rows),
            'task_timeout_seconds': configuration['goal_config']['task_distribution']['task_timeout_seconds'],
            'scope': 'Native-action witnesses from goal longitudinal centers and +/-4.9 m boundaries, '
                     'traffic speed endpoints, 25 m/s preceding PASS speed; initial test fixtures only are positioned.',
            'cases': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-metadata', type=Path, default=ROOT / 'task_wrapper/models/ppo_pass_simple_scratch_seed7_1m_20261130.json')
    parser.add_argument('--settings', type=Path, default=ROOT / 'task_wrapper/sampled_tasks.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'task_wrapper/results/random6_reachability.json')
    args = parser.parse_args()
    configuration = json.loads(args.source_metadata.read_text())['environment']
    configuration['goal_config']['task_distribution'] = json.loads(args.settings.read_text())
    result = verify(configuration)
    result['settings_sha256'] = hashlib.sha256(args.settings.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'cases'}, indent=2))
    for case in result['cases']:
        if not case['success']:
            print(json.dumps({key: value for key, value in case.items() if key != 'actions'}))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
