"""Six random tasks in a row among 3-8 cars: the start and each task's target car are sampled.

Built on task_wrapper's one-car environment without changing it. Same tasks, success rules, actions and
88 inputs; what differs is the traffic, the start, the target draw, and a crash-risk input that covers every car.
"""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from highway_env.vehicle.behavior import IDMVehicle

from task_wrapper import RelativeTask
from task_wrapper.mixed_goals import MixedGoalManeuverEnv, MixedGoalSampledTaskEnv, StaticWaypointTask
from task_wrapper.task_distribution import TASKS

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = Path(__file__).with_name('settings.json')
ONE_CAR = ROOT / 'task_wrapper/models/ppo_mixed_static20_dynamic80_continue_seed7_3m.json'


ROAD_WIDTH = 12.0  # Three 4 m lanes: the most ego can be off its goal sideways.


def time_limit(scenario, distance):
    """Seconds for a task whose goal starts `distance` metres from ego, as a whole number of 0.1 s decisions."""
    settings = scenario['task_time']
    return round(float(settings['base_seconds'] + settings['seconds_per_meter'] * distance), 1)


def load_configuration(round_name='crash_cost', settings_path=SETTINGS):
    """The one-car environment settings, plus this folder's scenario and the chosen round's reward."""
    settings = json.loads(Path(settings_path).read_text(encoding='utf-8'))
    configuration = deepcopy(json.loads(ONE_CAR.read_text(encoding='utf-8'))['environment'])
    # vehicles_count stays 1 because the parent classes require it; _configure_traffic replaces that car.
    scenario = configuration['goal_config']['traffic_scenario'] = settings['scenario']
    # The parent takes one time limit per task and sets the episode length from it: give it the longest possible.
    tasks = configuration['goal_config']['task_distribution']
    farthest = max(scenario['target_max_distance'], tasks['static_waypoint']['distance_range'][1])
    tasks['task_timeout_seconds'] = time_limit(scenario, np.hypot(farthest, ROAD_WIDTH))
    weights = dict.fromkeys(configuration['reward_weights'], 0.0)
    configuration['reward_weights'] = {**weights, **settings['rounds'][round_name]['reward']}
    configuration['env_config'].update(scaling=6.0, centering_position=[0.4, 0.55])  # Show cars behind ego too.
    return configuration


class TrafficManeuverEnv(MixedGoalManeuverEnv):
    def __init__(self, render_mode=None, **configuration):
        violation = float(configuration['reward_weights']['route_violation'])
        super().__init__(render_mode=render_mode, **configuration)
        self.scenario = self.goal_config['traffic_scenario']
        # The parent sampler fixes this penalty at 50; use the reward table's value instead.
        self.route_penalty = self.reward_weights['route_violation'] = violation

    @property
    def traffic(self):
        return [car for car in self.highway.road.vehicles if car is not self.highway.vehicle]

    def _configure_traffic(self):
        for _ in range(200):
            if self._place_cars() and self._place_ego():
                return
        raise RuntimeError('No safe start found; lower cars or min_car_gap, or raise span.')

    def _place_cars(self):
        rng, road, s = self.highway.np_random, self.highway.road, self.scenario
        ego = self.highway.vehicle
        road.vehicles = [ego]
        low, high = s['cars']
        flow = rng.uniform(*s['flow_speed'])
        for _ in range(int(rng.integers(low, high + 1))):
            for _ in range(100):
                lane_id, x = int(rng.integers(self.env_config['lanes_count'])), 300 + rng.uniform(0, s['span'])
                if all(car.lane_index[2] != lane_id or abs(car.position[0] - x) >= s['min_car_gap']
                       for car in self.traffic):
                    break
            else:
                return False
            lane = road.network.get_lane(('0', '1', lane_id))
            speed = float(flow + rng.uniform(-s['speed_spread'], s['speed_spread']))
            car = IDMVehicle(road, lane.position(x, 0).astype(np.float64), lane.heading_at(x), speed,
                             target_speed=speed, enable_lane_change=s['lane_changes'])
            car.randomize_behavior()
            car.color = (235, 177, 88)
            road.vehicles.append(car)
        return True

    def _place_ego(self):
        rng, ego, s = self.highway.np_random, self.highway.vehicle, self.scenario
        low, high = s['start_speed']
        speed = float(rng.choice([v for v in ego.target_speeds if low <= v <= high]))
        lane_id = int(rng.integers(self.env_config['lanes_count']))
        lane = self.highway.road.network.get_lane(('0', '1', lane_id))
        for _ in range(100):
            x = 300 + rng.uniform(0, s['span'])
            if all(self._safe_gap(x, speed, car) for car in self.traffic if car.lane_index[2] == lane_id):
                ego.position, ego.heading = lane.position(x, 0).astype(np.float64), 0.0
                ego.speed = ego.target_speed = speed
                ego.speed_index = ego.speed_to_index(speed)
                ego.on_state_update()
                ego.target_lane_index = ego.lane_index
                return True
        return False

    def _safe_gap(self, x, speed, car):
        gap = car.position[0] - x
        closing = speed - car.speed if gap > 0 else car.speed - speed
        needed = self.scenario['start_bumper_gap'] + self.scenario['start_closing_seconds'] * max(0.0, closing)
        return abs(gap) - car.LENGTH >= needed

    def _generate_goal(self, options):
        """Placeholder goal on the nearest car; the sequence environment draws the real one straight after."""
        ego = self.highway.vehicle
        self._install_goal(min(self.traffic, key=lambda car: abs(car.position[0] - ego.position[0])), 'back')
        self.initial_scenario = {'cars': len(self.traffic), 'ego_lane': int(ego.lane_index[2]),
                                 'ego_speed': float(ego.speed)}

    def goal_place(self, car, slot):
        """(lane, x) of the middle of `slot` for `car`; the lane may lie off the road."""
        offsets, lane = self.goal_config['slot_offsets'], int(car.lane_index[2])
        side = -1 if slot in ('left', 'pass_left') else 1 if slot in ('right', 'pass_right') else 0
        along = {'front': offsets['front'], 'back': -offsets['back'], 'left': 0.0, 'right': 0.0}.get(
            slot, self.goal_config['pass_task']['clearance'] + self.goal_config['radius'])
        return lane + side, float(car.position[0] + along)

    def can_host(self, car, slot):
        """On the road, near enough, not blocked by another car, and not already satisfied by ego."""
        ego, s = self.highway.vehicle, self.scenario
        lane, x = self.goal_place(car, slot)
        if (car.crashed or car.lane_index != car.target_lane_index
                or not 0 <= lane < self.env_config['lanes_count']
                or abs(x - ego.position[0]) > s['target_max_distance']):
            return False
        if any(other is not car and other.lane_index[2] == lane and abs(other.position[0] - x) < s['slot_clearance']
               for other in self.traffic):
            return False
        return not (ego.lane_index[2] == lane and abs(ego.position[0] - x) <= self.goal_config['radius'])

    def navigation_state(self):
        """Crash risk is the highest over every car ahead in ego's path, not only the target."""
        state = super().navigation_state()
        ego, horizon = self.highway.vehicle, self.goal_config['maneuver_guidance']['ttc_horizon']
        risk = state['collision_risk']
        for car in self.traffic:
            gap, closing = car.position[0] - ego.position[0], ego.speed - car.speed
            if gap > 0 and closing > 0 and abs(car.position[1] - ego.position[1]) < (ego.WIDTH + car.WIDTH) / 2:
                seconds = max(0.0, gap - (ego.LENGTH + car.LENGTH) / 2) / closing
                risk = max(risk, float(np.clip(1 - seconds / horizon, 0, 1)))
        state['tracking_error'] += 0.1 * (risk - state['collision_risk'])
        state['collision_risk'] = risk
        return state


class TrafficSequenceEnv(MixedGoalSampledTaskEnv):
    """Draw the task first, then a car uniformly among those that can host it."""
    maneuver_env_class = TrafficManeuverEnv

    def reset(self, *, seed=None, options=None):
        if seed is not None or not hasattr(self, 'target_rng'):
            self.target_rng = np.random.default_rng(None if seed is None else np.random.SeedSequence([seed, 5081]))
        self.previous_target = None
        return super().reset(seed=seed, options=options)

    def _choose(self):
        """(wanted task, task used, car). If no car can host the wanted task, try the others in random order."""
        if self.task_rng.random() < self.static_probability:
            return 'static', 'static', None
        order = [TASKS[i] for i in self.task_rng.permutation(len(TASKS))]
        for slot in order:
            cars = [car for car in self.base.traffic if self.base.can_host(car, slot)]
            if cars:
                return order[0], slot, cars[int(self.target_rng.integers(len(cars)))]
        return order[0], 'static', None

    def _draw(self):
        base, ego = self.base, self.base.highway.vehicle
        wanted, slot, car = self._choose()
        if car is not None:
            # The old target becomes ordinary traffic again; a STATIC task keeps it as reference.
            base.anchor.enable_lane_change = base.scenario['lane_changes']
            base.anchor = car
            base.anchor_id = base.highway.road.vehicles.index(car)
        if base.scenario['restart_origin']:
            base.episode_origin = np.array([ego.position[0], 0.0])
        self._activate(StaticWaypointTask() if car is None else RelativeTask(base.anchor_id, slot))
        goal_distance = base.distance_to_goal()
        self.timeout = time_limit(base.scenario, goal_distance)  # Farther goals get more time.
        self.draws.append({
            'task_index': len(self.draws), 'slot': slot, 'wanted_slot': wanted,
            'car_id': None if car is None else base.anchor_id,
            'same_car': None if car is None or self.previous_target is None else car is self.previous_target,
            'car_gap': None if car is None else float(car.position[0] - ego.position[0]),
            'car_speed': None if car is None else float(car.speed), 'goal_distance': goal_distance,
            'time_limit': self.timeout, 'cars': len(base.traffic), 'started_at': self.task_started_at,
            'deadline': self.task_started_at + self.timeout,
            'goal_type': 'static' if car is None else 'dynamic',
            'goal_position_at_activation': base.goal_position.tolist()})
        if car is not None:
            self.previous_target = car


def make_env(round_name='crash_cost', **kwargs):
    return TrafficSequenceEnv(load_configuration(round_name), **kwargs)
