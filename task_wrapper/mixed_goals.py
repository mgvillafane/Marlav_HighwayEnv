"""Online mixtures of fixed road waypoints and the six moving-car tasks."""
from dataclasses import dataclass
import math

from gymnasium import spaces
import numpy as np

from task_wrapper.task_distribution import (
    TOKENS, RandomTaskManeuverEnv, SampledTaskEnv, TaskEmbeddingExtractor, TokenEmbedding,
)

MIXED_TOKENS = (*TOKENS, 'static')  # Existing checkpoint token IDs retain their meaning.


def validate_static_settings(settings):
    probability = settings['static_probability']
    if (isinstance(probability, bool) or not isinstance(probability, (int, float))
            or not math.isfinite(probability) or not 0 <= probability <= 1):
        raise ValueError('static_probability must be a finite number in [0, 1].')
    static = settings.get('static_waypoint', {})
    distance = static.get('distance_range', [])
    if (len(distance) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                    and math.isfinite(x) for x in distance)
            or not 60 <= distance[0] <= distance[1] <= 120):
        raise ValueError('Static distance_range must be ordered within 60..120 m ahead of ego.')
    if static.get('completion') != 'drive_through':
        raise ValueError('Static waypoints use drive_through completion, without stopping or a hold.')


class MixedTaskEmbeddingExtractor(TaskEmbeddingExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space)
        self.extractors['active_task_token'] = TokenEmbedding(token_count=len(MIXED_TOKENS))


@dataclass(frozen=True)
class StaticWaypointTask:
    car_id: int | None = None
    slot: str = 'static'

    @property
    def is_pass(self):
        return False


class MixedGoalManeuverEnv(RandomTaskManeuverEnv):
    def __init__(self, *args, **kwargs):
        self.static_waypoint = None
        self.static_lane_index = None
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Dict({**self.observation_space.spaces,
            'slot': spaces.Box(0, 1, (5,), np.float32)})

    def reset(self, **kwargs):
        self.static_waypoint = self.static_lane_index = None
        return super().reset(**kwargs)

    def _update_goal(self):
        if self.static_waypoint is None:
            return super()._update_goal()
        self.goal_position = self.static_waypoint.copy()
        self.slot_lane_index = self.static_lane_index
        self.goal_lane = int(self.static_lane_index[2])

    def in_slot(self):
        if self.static_waypoint is None:
            return super().in_slot()
        longitudinal, lateral = self.slot_error()
        return bool(abs(longitudinal) < self.goal_config['radius']
                    and abs(lateral) < self.goal_config['lateral_tolerance'])

    def shaping_errors(self):
        if self.static_waypoint is None:
            return super().shaping_errors()
        return abs(self.slot_error()[1]), 0.0, 0.0

    def navigation_state(self):
        state = super().navigation_state()
        if self.static_waypoint is None:
            return state
        settings = self.goal_config['maneuver_guidance']
        # Maintain the traffic car's pace when travelling through the fixed point.
        # This also avoids encouraging repeated static goals to race away from it.
        preferred = float(self.anchor.speed)
        speed_error = preferred - self.highway.vehicle.speed
        longitudinal, lateral = self.slot_error()
        state.update(preferred_speed=preferred, speed_error=speed_error, merge_fraction=0.0,
            lateral=lateral,
            route_cost=(settings.get('route_longitudinal_weight', 1.0) * abs(longitudinal)
                        + settings['route_lateral_weight'] * abs(lateral)
                        + settings['route_speed_weight'] * abs(speed_error)),
            tracking_error=(0.4 * min(1.0, abs(lateral) / settings['lateral_scale'])
                            + 0.25 * min(1.0, abs(longitudinal) / settings['longitudinal_scale'])
                            + 0.25 * min(1.0, abs(speed_error) / settings['speed_scale'])
                            + 0.1 * state['collision_risk']))
        return state

    def _observation(self, raw):
        observation = super()._observation(raw)
        static = self.static_waypoint is not None
        # The first four entries remain FRONT, BACK, LEFT, RIGHT.
        observation['slot'] = np.array([*observation['slot'], float(static)], dtype=np.float32)
        if static and 'slot_error' in observation:
            observation['slot_error'][2] = 0.0  # No speed matching is required to cross a fixed point.
        return observation


class MixedGoalSampledTaskEnv(SampledTaskEnv):
    maneuver_env_class = MixedGoalManeuverEnv

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.static_probability = float(self.settings['static_probability'])
        self.observation_space = spaces.Dict({**self.observation_space.spaces,
            'task_progress': spaces.Box(0, 1, (6,), np.float32),
            'active_task_token': spaces.Box(0, len(MIXED_TOKENS) - 1, (1,), np.int64)})

    def reset(self, *, seed=None, options=None):
        if seed is not None or not hasattr(self, 'waypoint_rng'):
            self.waypoint_rng = np.random.default_rng(None if seed is None else np.random.SeedSequence([seed, 3911]))
        return super().reset(seed=seed, options=options)

    def _activate(self, task):
        base = self.base
        base.static_waypoint = base.static_lane_index = None
        if task.slot == 'static':
            lane_id = int(self.waypoint_rng.integers(base.env_config['lanes_count']))
            base.static_lane_index = (*base.anchor.lane_index[:2], lane_id)
            lane = base.highway.road.network.get_lane(base.static_lane_index)
            ego_s, _ = lane.local_coordinates(base.highway.vehicle.position)
            distance = float(self.waypoint_rng.uniform(*self.settings['static_waypoint']['distance_range']))
            target_s = ego_s + distance
            if target_s >= lane.length - base.goal_config['radius']:
                raise ValueError('Static waypoint would lie beyond the road.')
            base.static_waypoint = lane.position(target_s, 0).astype(np.float64)
        super()._activate(task)
        if task.slot == 'static':
            base.goal_config['hold_seconds'] = 1 / base.env_config['policy_frequency']
            base.hold_required = 1

    def _draw(self):
        if self.static_probability and self.task_rng.random() < self.static_probability:
            self._activate(StaticWaypointTask())
            self.draws.append({'task_index': len(self.draws), 'slot': 'static', 'car_id': None,
                'started_at': self.task_started_at, 'deadline': self.task_started_at + self.timeout})
        else:
            super()._draw()
        self.draws[-1].update(goal_type='static' if self.current_task.slot == 'static' else 'dynamic',
                             goal_position_at_activation=self.base.goal_position.tolist())

    def _observation(self):
        if self.current_task is None or self.current_task.slot != 'static':
            observation = super()._observation()
            observation['task_progress'] = np.append(observation['task_progress'], np.float32(0))
            return observation
        observation = dict(self.base._observation(self.base.highway.observation_type.observe()))
        elapsed = float(self.base.highway.time) - self.task_started_at
        observation.update(task_progress=np.eye(6, dtype=np.float32)[5],
            passing_route=np.zeros(2, dtype=np.float32),
            active_task_token=np.array([MIXED_TOKENS.index('static')], dtype=np.int64),
            task_budget=np.array([self.task_index / self.task_count, max(0, 1 - elapsed / self.timeout)], dtype=np.float32))
        return observation

    def _info(self, info, **kwargs):
        info = super()._info(info, **kwargs)
        info.update(task_sampling='static_dynamic_mixture', static_probability=self.static_probability,
                    goal_type=(None if self.current_task is None else
                               'static' if self.current_task.slot == 'static' else 'dynamic'))
        return info
