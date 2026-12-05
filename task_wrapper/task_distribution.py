"""Online random tasks with independent deadlines and an embedding of the current task."""
from copy import deepcopy
from dataclasses import asdict
import math

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from torch import nn
from stable_baselines3.common.torch_layers import CombinedExtractor

from baseline_dynamic_waypoint.maneuver_guidance import ManeuverGuidanceEnv
from task_wrapper import RelativeTask
from task_wrapper.passing import PassingManeuverEnv

TASKS = ('front', 'back', 'left', 'right', 'pass_left', 'pass_right')
TOKENS = ('done', *TASKS)


class TokenEmbedding(nn.Module):
    def __init__(self, dimension=8, token_count=len(TOKENS)):
        super().__init__()
        self.output_dim = dimension
        self.embedding = nn.Embedding(token_count, dimension)

    def forward(self, tokens):
        return self.embedding(tokens.long()).flatten(start_dim=1)


class TaskEmbeddingExtractor(CombinedExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space)
        self.extractors['active_task_token'] = TokenEmbedding()
        self._features_dim += 7


def validate_distribution(settings):
    if 'plans' in settings:
        raise ValueError('Plan templates have been removed; configure individual random tasks.')
    if settings.get('sampling') != 'uniform_with_replacement' or tuple(settings.get('tasks', ())) != TASKS:
        raise ValueError(f'Sample uniformly with replacement from all six tasks: {TASKS}.')
    count = settings.get('tasks_per_episode')
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError('tasks_per_episode must be a positive integer.')
    timeout = settings.get('task_timeout_seconds')
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('task_timeout_seconds must be finite and positive.')
    if 'static_probability' in settings:
        from task_wrapper.mixed_goals import validate_static_settings
        validate_static_settings(settings)


def sampling_configuration(configuration):
    """Keep every goal on road and allow ego to gain or lose ground on the target."""
    configuration = deepcopy(configuration)
    settings = configuration['goal_config']['task_distribution']
    validate_distribution(settings)
    env = configuration['env_config']
    if env['lanes_count'] != 3 or env['vehicles_count'] != 1 or env.get('traffic_behavior') != 'constant_speed':
        raise ValueError('Random tasks require three lanes and one constant-speed traffic car.')
    ticks = settings['task_timeout_seconds'] * env['policy_frequency']
    if ticks < 1 or not math.isclose(ticks, round(ticks)):
        raise ValueError('Task timeout must be a whole number of policy decisions.')
    env['duration'] = settings['tasks_per_episode'] * settings['task_timeout_seconds'] + 1 / env['policy_frequency']
    env['randomize_traffic_lane'] = False
    speeds = env['action']['target_speeds']
    increment = speeds[1] - speeds[0]
    if increment <= 0 or not np.allclose(np.diff(speeds), increment):
        raise ValueError('MDPVehicle requires uniformly spaced target speeds.')
    # 5 m/s permits returning behind even the slowest (12 m/s) target within 20 s.
    env['action']['target_speeds'] = np.arange(5.0, max(speeds) + increment / 2, increment).tolist()
    low, high = env['traffic_speed_range']
    if not 5.0 < low <= high < max(speeds):
        raise ValueError('Ego must be able to drive both slower and faster than all traffic.')
    if not set(('front', 'back', 'left', 'right')).issubset(configuration['goal_config'].get('enabled_slots', TASKS)):
        raise ValueError('All four slot tasks must be enabled.')
    # The PASS route penalty follows reward_weights.route_violation when a run sets it (Track B's
    # rescaled rewards); without it, every earlier run's 50 is kept.
    route_penalty = float(configuration['reward_weights'].get('route_violation', 50.0))
    if not math.isfinite(route_penalty) or route_penalty < 0:
        raise ValueError('reward_weights.route_violation must be finite and nonnegative.')
    configuration['goal_config']['pass_task'] = {
        'clearance': 15.0, 'route_penalty': route_penalty, 'conditioning': 'side',
        'lane_rule': 'after_entry', 'bounded_success': True}
    return configuration


class RandomTaskManeuverEnv(PassingManeuverEnv):
    """PASS includes approaching its side lane; the lane constraint starts at entry."""
    def _configure_traffic(self):
        super()._configure_traffic()
        traffic = next(car for car in self.highway.road.vehicles if car is not self.highway.vehicle)
        lane = self.highway.road.network.get_lane((*traffic.lane_index[:2], 1))
        traffic.position = lane.position(float(traffic.position[0]), 0).astype(np.float64)
        traffic.on_state_update()
        traffic.target_lane_index = traffic.lane_index

    def set_relative_task(self, task):
        super().set_relative_task(task)
        self.route_failed = False
        self.pass_lane_entered = bool(task.is_pass and abs(self.pass_state()[1]) < self.goal_config['lateral_tolerance'])

    def in_slot(self):
        if self.passing:
            lead, _ = self.pass_state()
            return super().in_slot() and lead <= self.relative_task.pass_clearance + 2 * self.goal_config['radius']
        return super().in_slot()

    def step(self, action):
        obs, reward, terminated, truncated, info = ManeuverGuidanceEnv.step(self, action)
        violation = False
        if self.passing:
            inside_lane = abs(self.pass_state()[1]) < self.goal_config['lateral_tolerance']
            violation = self.pass_lane_entered and not inside_lane and not (terminated or truncated)
            self.pass_lane_entered = self.pass_lane_entered or inside_lane
        penalty = -float(self.route_penalty) if violation else 0.0
        self.last_components['route_violation'] = penalty
        self.episode_totals['route_violation'] += penalty
        if violation:
            self.route_failed, terminated = True, True
            self.status = 'PASS ROUTE VIOLATION'
            info.update(is_success=False, is_route_violation=True, termination_reason=self.status)
        info.update(reward_components=dict(self.last_components), episode_reward_components=dict(self.episode_totals))
        return obs, float(reward + penalty), terminated, truncated, info


class SampledTaskEnv(gym.Wrapper):
    """No prescribed order: draw the next task only after the current one succeeds."""
    maneuver_env_class = RandomTaskManeuverEnv

    def __init__(self, configuration, *, render_mode=None, fast_observation=True):
        self.configuration = sampling_configuration(configuration)
        self.settings = self.configuration['goal_config']['task_distribution']
        self.task_count = self.settings['tasks_per_episode']
        self.timeout = float(self.settings['task_timeout_seconds'])
        self._current_task = None
        self.history, self.draws = [], []
        self.task_index, self.task_started_at = 0, 0.0
        self._finished = True
        base = self.maneuver_env_class(render_mode=render_mode, **self.configuration)
        if fast_observation:
            from baseline_DQN.fast_observation import enable_fast_observation
            enable_fast_observation(base)
        super().__init__(base)
        self.base = base
        self.default_hold_seconds = base.goal_config['hold_seconds']
        self.observation_space = spaces.Dict({**base.observation_space.spaces,
            # Compatibility keys encode CURRENT goal semantics, not sequence positions.
            'task_progress': spaces.Box(0, 1, (5,), np.float32),
            'passing_route': spaces.Box(0, 1, (2,), np.float32),
            'active_task_token': spaces.Box(0, len(TOKENS)-1, (1,), np.int64),
            'task_budget': spaces.Box(0, 1, (2,), np.float32)})

    @property
    def current_task(self):
        return self._current_task

    def _activate(self, task):
        base = self.base
        self._current_task = task
        base.anchor.enable_lane_change = False
        base.anchor.target_lane_index = base.anchor.lane_index
        base.slot = 'front' if task.is_pass else task.slot
        base.set_relative_task(task)
        hold = 0.1 if task.is_pass else self.default_hold_seconds
        base.goal_config['hold_seconds'] = hold
        base.hold_required = max(1, round(hold * base.env_config['policy_frequency']))
        base.hold_steps = base.hold_gap_steps = 0
        base.front_side_reached = False
        base._update_goal()
        base.previous_distance = base.distance_to_goal()
        base.previous_shaping_errors = base.shaping_errors()
        base.status = 'Driving'
        self.task_started_at = float(base.highway.time)

    def _draw(self):
        task = RelativeTask(1, TASKS[int(self.task_rng.integers(len(TASKS)))])
        self._activate(task)
        self.draws.append({'task_index': len(self.draws), 'slot': task.slot, 'car_id': 1,
                           'started_at': self.task_started_at, 'deadline': self.task_started_at + self.timeout})

    def _observation(self):
        observation = dict(self.base._observation(self.base.highway.observation_type.observe()))
        slot = self.current_task.slot if self.current_task else 'done'
        category = (4 if slot == 'done' else 0 if slot == 'back' else 1 if slot in ('left', 'right')
                    else 2 if slot.startswith('pass_') else 3)
        elapsed = float(self.base.highway.time) - self.task_started_at
        observation.update(task_progress=np.eye(5, dtype=np.float32)[category],
            passing_route=np.array([slot in ('left', 'pass_left'), slot in ('right', 'pass_right')], dtype=np.float32),
            active_task_token=np.array([TOKENS.index(slot)], dtype=np.int64),
            task_budget=np.array([self.task_index / self.task_count,
                                  max(0, 1 - elapsed / self.timeout) if self.current_task else 0], dtype=np.float32))
        return observation

    def _info(self, info, *, completed=None, sampled=False, success=False, task_timeout=False):
        info = dict(info)
        elapsed = float(self.base.highway.time) - self.task_started_at
        info.update(is_success=bool(success), task_sampling='uniform_with_replacement',
            task_index=self.task_index, task_count=self.task_count, completed_tasks=len(self.history),
            task_completed=completed is not None, completed_task=deepcopy(completed),
            task_history=deepcopy(self.history), sampled_tasks=deepcopy(self.draws),
            task_sampled=bool(sampled), planned_side='mixed',
            active_task=None if self.current_task is None else asdict(self.current_task),
            task_kind=None if self.current_task is None else self.current_task.slot,
            task_elapsed_seconds=elapsed if self.current_task else 0.0,
            task_timeout_seconds=self.timeout,
            task_time_remaining=max(0, self.timeout - elapsed) if self.current_task else 0.0,
            is_task_timeout=bool(task_timeout))
        return info

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError('Random-task reset accepts no fixed plans, forced tasks, or passing sides.')
        self._finished = True
        self._current_task = None
        self.history, self.draws, self.task_index = [], [], 0
        if seed is not None or not hasattr(self, 'task_rng'):
            self.task_rng = np.random.default_rng(None if seed is None else np.random.SeedSequence([seed, 917]))
        self.base.goal_config['hold_seconds'] = self.default_hold_seconds
        _, info = self.env.reset(seed=seed, options={'slot': 'back'})
        self.vehicle_registry = dict(enumerate(self.base.highway.road.vehicles))
        self._draw()
        self._finished = False
        info.update(self.base._info(False, False, False))
        info['vehicle_registry'] = [{'car_id': i, 'is_ego': car is self.base.highway.vehicle,
                                    'lane': int(car.lane_index[2])} for i, car in self.vehicle_registry.items()]
        return self._observation(), self._info(info, sampled=True)

    def step(self, action):
        if self._finished:
            raise gym.error.ResetNeeded('Call reset before stepping a new or finished random-task episode.')
        _, reward, terminated, truncated, info = self.env.step(action)
        completed, sampled, success, task_timeout = None, False, False, False
        elapsed = float(self.base.highway.time) - self.task_started_at
        failed = info['is_collision'] or info.get('is_anchor_lost', False) or info.get('is_route_violation', False)
        if info['is_success'] and not failed:
            completed = {**self.draws[-1], 'elapsed_time': float(self.base.highway.time),
                         'task_seconds': elapsed, 'success': True,
                         'ego_position': self.base.highway.vehicle.position.tolist(),
                         'anchor_position': self.base.anchor.position.tolist()}
            self.history.append(completed)
            self.task_index += 1
            success = self.task_index == self.task_count
            if success:
                self._current_task = None
                terminated, truncated = True, False
                self.base.status = 'ALL TASKS COMPLETE'
                info['termination_reason'] = self.base.status
            else:
                self._draw()
                sampled, terminated, truncated = True, False, False
                info.update(self.base._info(False, False, False))
        elif not failed and (elapsed >= self.timeout - 1e-9 or truncated):
            task_timeout = True
            if not info['is_timeout']:
                penalty = -float(self.base.reward_weights.get('timeout', 0))
                reward += penalty
                self.base.last_components['timeout'] += penalty
                self.base.episode_totals['timeout'] += penalty
            self.base.status = 'TASK TIMED OUT'
            info.update(self.base._info(False, False, True), termination_reason=self.base.status)
            terminated, truncated = False, True
        self._finished = bool(terminated or truncated)
        info.update(reward_components=dict(self.base.last_components), episode_reward_components=dict(self.base.episode_totals))
        return self._observation(), float(reward), bool(terminated), bool(truncated), self._info(
            info, completed=completed, sampled=sampled, success=success, task_timeout=task_timeout)

    def render(self):
        return self.base.render()
