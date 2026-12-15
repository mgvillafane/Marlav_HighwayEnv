"""Random tasks one after another among 3-8 cars: the start and each task's target car are sampled.

An episode ends only with a crash or when a task runs out of time. Finishing a task brings the next random one.
Built on task_wrapper's one-car environment without changing it. Same tasks, success rules, actions and 88 inputs;
what differs is the traffic, the start, the target draw, the reward, and a crash-risk input that covers every car.
"""
from copy import deepcopy
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from highway_env.vehicle.behavior import IDMVehicle

from task_wrapper import RelativeTask
from task_wrapper.mixed_goals import MixedGoalManeuverEnv, MixedGoalSampledTaskEnv, StaticWaypointTask
from task_wrapper.task_distribution import TASKS
from traffic_tasks.reward import COMPONENTS, crash_risk, reward_components

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = Path(__file__).with_name('settings.json')
ONE_CAR = ROOT / 'task_wrapper/models/ppo_mixed_static20_dynamic80_continue_seed7_3m.json'


ROAD_WIDTH = 12.0  # Three 4 m lanes: the most ego can be off its goal sideways.


# The hand-made hints in `navigation`: the lateral target of the staged route, the error to the preferred speed, the
# preferred speed itself and the two route stages of FRONT. Scenario {"hide_guidance": true} sets them to zero.
GUIDANCE = (7, 8, 9, 10, 11)
# All hand-made hints: GUIDANCE plus FRONT's merge clearance (how far past the hand-set pass margin ego is, i.e. when
# it may cut in). Scenario {"hide_hints": true} sets these six to zero. Crash risk (15) stays: it summarises what the
# car inputs already show, and the reward's risk term uses it.
HINTS = (*GUIDANCE, 12)


def time_limit(scenario, distance):
    """Seconds for a task whose goal starts `distance` metres from ego, as a whole number of 0.1 s decisions."""
    settings = scenario['task_time']
    return round(float(settings['base_seconds'] + settings['seconds_per_meter'] * distance), 1)


def load_configuration(settings_path=SETTINGS, reward=None, scenario=None):
    """The one-car environment settings, plus this folder's scenario and reward (the arguments override entries)."""
    settings = json.loads(Path(settings_path).read_text(encoding='utf-8'))
    configuration = deepcopy(json.loads(ONE_CAR.read_text(encoding='utf-8'))['environment'])
    # vehicles_count stays 1 because the parent classes require it; _configure_traffic replaces that car.
    scenario = configuration['goal_config']['traffic_scenario'] = {**settings['scenario'], **(scenario or {})}
    # The parent takes one time limit per task and sets the episode length from it: give it the longest possible.
    tasks = configuration['goal_config']['task_distribution']
    farthest = max(scenario['target_max_distance'], tasks['static_waypoint']['distance_range'][1])
    tasks['task_timeout_seconds'] = time_limit(scenario, np.hypot(farthest, ROAD_WIDTH))
    configuration['goal_config']['traffic_reward'] = {**settings['reward'], **(reward or {})}
    # The parents' reward is not used: reward.py computes all of it.
    configuration['reward_weights'] = dict.fromkeys(configuration['reward_weights'], 0.0)
    configuration['env_config'].update(scaling=6.0, centering_position=[0.4, 0.55])  # Show cars behind ego too.
    return configuration


class TrafficManeuverEnv(MixedGoalManeuverEnv):
    def __init__(self, render_mode=None, **configuration):
        super().__init__(render_mode=render_mode, **configuration)
        self.scenario = self.goal_config['traffic_scenario']
        self.highway.config['duration'] = float('inf')  # Only a crash or a task's time limit ends an episode.

    @property
    def traffic(self):
        return [car for car in self.highway.road.vehicles if car is not self.highway.vehicle]

    def _configure_traffic(self, keep_plan=False):
        """The start: number of cars, ego's lane, speed and place among the cars are drawn once (the plan), each
        equally likely; only positions are redrawn until the start is safe, so no value is lost to the redraws.
        keep_plan=True redraws the positions for the same plan (the first task's scene redraws)."""
        highway, fixed, s = self.highway, self.scenario.get('fixed_start'), self.scenario
        usual = highway.np_random
        if fixed is not None:  # Ablation: every episode starts from the same cars, places and speeds.
            highway.np_random = highway.road.np_random = np.random.default_rng(fixed)
        try:
            if s['ego_place'] == 'even_among_cars' and not (keep_plan and getattr(self, 'start_plan', None)):
                rng, ego = highway.np_random, highway.vehicle
                cars = int(rng.integers(s['cars'][0], s['cars'][1] + 1))
                low, high = s['start_speed']
                self.start_plan = {
                    'cars': cars, 'place': int(rng.integers(cars + 1)),
                    'lane': int(rng.integers(self.env_config['lanes_count'])),
                    'speed': float(rng.choice([v for v in ego.target_speeds if low <= v <= high]))}
            for _ in range(200):
                if self._place_cars() and self._place_ego():
                    return
            raise RuntimeError('No safe start found; lower cars or min_car_gap, or raise span.')
        finally:
            if fixed is not None:
                highway.np_random = highway.road.np_random = usual

    def _place_cars(self):
        rng, road, s = self.highway.np_random, self.highway.road, self.scenario
        ego = self.highway.vehicle
        road.vehicles = [ego]
        low, high = s['cars']
        self.flow = rng.uniform(*s['flow_speed'])
        count = self.start_plan['cars'] if s['ego_place'] == 'even_among_cars' else int(rng.integers(low, high + 1))
        for _ in range(count):
            for _ in range(100):
                lane_id, x = int(rng.integers(self.env_config['lanes_count'])), 300 + rng.uniform(0, s['span'])
                if all(car.lane_index[2] != lane_id or abs(car.position[0] - x) >= s['min_car_gap']
                       for car in self.traffic):
                    break
            else:
                return False
            lane = road.network.get_lane(('0', '1', lane_id))
            speed = self._car_speed()
            car = IDMVehicle(road, lane.position(x, 0).astype(np.float64), lane.heading_at(x), speed,
                             target_speed=speed, enable_lane_change=s['lane_changes'])
            car.randomize_behavior()
            car.color = (235, 177, 88)
            road.vehicles.append(car)
        return True

    def _car_speed(self):
        spread = self.scenario['speed_spread']
        return float(self.flow + self.highway.np_random.uniform(-spread, spread))

    def keep_traffic_near(self):
        """Episodes have no fixed length: a car far from ego re-enters at the other end. True if anything moved."""
        ego, rng, s, moved = self.highway.vehicle, self.highway.np_random, self.scenario, False
        for car in self.traffic:
            gap, far = car.position[0] - ego.position[0], s['recycle_distance']
            if (car is self.anchor and not car.crashed) or (abs(gap) <= far and not car.crashed):
                continue
            x = ego.position[0] - np.sign(gap) * rng.uniform(far - 30, far)
            lane = self.highway.road.network.get_lane(('0', '1', int(rng.integers(self.env_config['lanes_count']))))
            place = lane.position(x, 0).astype(np.float64)
            if any(other is not car and abs(other.position[1] - place[1]) < 3
                   and abs(other.position[0] - x) < s['min_car_gap'] for other in self.traffic):
                continue  # Occupied: try again at the next decision.
            car.position, car.heading, car.crashed = place, 0.0, False
            car.speed = car.target_speed = self._car_speed()
            car.on_state_update()
            car.target_lane_index, moved = car.lane_index, True
        if ego.position[0] > 6000:  # The simulated road is 10 km long: move everything back together.
            for car in self.highway.road.vehicles:
                car.position[0] -= 5000
                car.on_state_update()
            self.episode_origin[0] -= 5000
            if self.static_waypoint is not None:
                self.static_waypoint[0] -= 5000
            self._update_goal()
            moved = True
        return moved

    def _place_ego(self):
        rng, ego, s = self.highway.np_random, self.highway.vehicle, self.scenario
        even = s['ego_place'] == 'even_among_cars' and type(self)._start_x is TrafficManeuverEnv._start_x
        if s['ego_place'] == 'even_among_cars':
            speed, lane_id = self.start_plan['speed'], self.start_plan['lane']
        else:  # The first version: drawn again with every redraw of the start.
            low, high = s['start_speed']
            speed = float(rng.choice([v for v in ego.target_speeds if low <= v <= high]))
            lane_id = int(rng.integers(self.env_config['lanes_count']))
        lane = self.highway.road.network.get_lane(('0', '1', lane_id))
        if even:
            # ego's place among the cars comes from the plan, then a point in that gap of the 200 m. A point drawn
            # along the 200 m put ego behind or ahead of all cars 4-7% less often than between them.
            ahead = sorted(car.position[0] for car in self.traffic)
            place = self.start_plan['place']
            low = 300.0 if place == 0 else ahead[place - 1]
            high = 300.0 + s['span'] if place == len(ahead) else ahead[place]
            low, high = min(low, high), max(low, high)
        for _ in range(100):
            x = float(rng.uniform(low, high)) if even else self._start_x()
            if all(self._safe_gap(x, speed, car) for car in self.traffic if car.lane_index[2] == lane_id):
                ego.position, ego.heading = lane.position(x, 0).astype(np.float64), 0.0
                ego.speed = ego.target_speed = speed
                ego.speed_index = ego.speed_to_index(speed)
                ego.on_state_update()
                ego.target_lane_index = ego.lane_index
                return True
        return False

    def _start_x(self):
        return 300 + self.highway.np_random.uniform(0, self.scenario['span'])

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

    def open_road(self):
        """Where ego can drive relative to the traffic as it is now: [lane, metre], metre 0 being 120 m behind ego.

        Cars abreast can close all three lanes; a goal beyond such a wall may stay out of reach. Traffic moves at
        similar speeds, so this picture in the moving frame is a good guess for the next seconds.
        """
        ego, lanes, size = self.highway.vehicle, self.env_config['lanes_count'], 241
        metres = np.arange(size) - 120.0
        free = np.ones((lanes, size), dtype=bool)
        for car in self.traffic:
            free[car.lane_index[2], abs(metres - (car.position[0] - ego.position[0])) < 8] = False
        reached = np.zeros_like(free)
        waiting = [(int(ego.lane_index[2]), 120)]
        while waiting:
            lane, start = waiting.pop()
            if reached[lane, start]:
                continue
            first = last = start
            while first > 0 and free[lane, first - 1]:
                first -= 1
            while last < size - 1 and free[lane, last + 1]:
                last += 1
            reached[lane, first:last + 1] = True
            for side in (lane - 1, lane + 1):
                if 0 <= side < lanes:
                    entry = np.flatnonzero(free[side, first:last + 1] & ~reached[side, first:last + 1])
                    # One entry point per separate gap is enough.
                    waiting += [(side, first + int(i)) for k, i in enumerate(entry) if k == 0 or entry[k - 1] != i - 1]
        return reached

    def can_host(self, car, slot, open_road=None):
        """On the road, near enough, free, reachable between the other cars, and not already satisfied by ego."""
        ego, s = self.highway.vehicle, self.scenario
        lane, x = self.goal_place(car, slot)
        if (car.crashed or car.lane_index != car.target_lane_index
                or not 0 <= lane < self.env_config['lanes_count']
                or abs(x - ego.position[0]) > s['target_max_distance']):
            return False
        # Free now and when ego can be there, about 3 s plus the distance at 8 m/s relative speed, at present speeds.
        arrival = 3 + abs(x - ego.position[0]) / 8
        for other in self.traffic:
            if other is not car and other.lane_index[2] == lane:
                gap, drift = other.position[0] - x, other.speed - car.speed
                if min(abs(gap), abs(gap + arrival * drift)) < s['slot_clearance']:
                    return False
        open_road = self.open_road() if open_road is None else open_road
        ahead = round(x - ego.position[0])
        if abs(ahead) <= 120 and not open_road[lane, 120 + ahead]:  # Farther goals: the traffic will have changed.
            return False
        return not (ego.lane_index[2] == lane and abs(ego.position[0] - x) <= self.goal_config['radius'])

    def collision_risk(self):
        """Highest over every car ahead in ego's path, not only the target."""
        ego, horizon, risk = self.highway.vehicle, self.goal_config['maneuver_guidance']['ttc_horizon'], 0.0
        for car in self.traffic:
            gap, closing = car.position[0] - ego.position[0], ego.speed - car.speed
            if gap > 0 and closing > 0 and abs(car.position[1] - ego.position[1]) < (ego.WIDTH + car.WIDTH) / 2:
                seconds = max(0.0, gap - (ego.LENGTH + car.LENGTH) / 2) / closing
                risk = max(risk, 1 - seconds / horizon)
        return float(risk)

    def navigation_state(self):
        state = super().navigation_state()
        state['collision_risk'] = self.collision_risk()
        return state

    def advance(self, action):
        """One decision: the parents' goal, hold and PASS rules, without their reward and episode endings."""
        raw = self.env.step(int(action))[0]
        crash, lost = bool(self.highway.vehicle.crashed), self.anchor_lost()
        if not lost:
            self._update_goal()
        inside = not (crash or lost) and self.in_slot()
        if inside:
            self.hold_steps, self.hold_gap_steps = self.hold_steps + 1, 0
        else:
            self.hold_gap_steps += 1
            if crash or lost or self.hold_gap_steps > self.hold_grace_steps:
                self.hold_steps = 0
        done = inside and self.hold_steps >= self.hold_required
        violation = False
        if self.passing and not (done or crash or lost):
            in_lane = abs(self.pass_state()[1]) < self.goal_config['lateral_tolerance']
            violation = self.pass_lane_entered and not in_lane
            self.pass_lane_entered = in_lane  # After a violation the same PASS starts over.
        if self.static_waypoint is not None and not (done or crash):
            violation = self.slot_error()[0] < -self.goal_config['radius']  # Drove past the fixed point.
        self.status = 'COLLISION' if crash else 'HOLDING' if inside else 'Driving'
        return raw, done, crash, lost, inside, violation


class TrafficSequenceEnv(MixedGoalSampledTaskEnv):
    """Draw the task first, then a car uniformly among those that can host it.

    task_choice "exact" (default) keeps the drawn task; "substitute" is the first version, which switched to another
    task when no car could host the drawn one (12-14% of dynamic draws, mostly LEFT, RIGHT and PASS).
    """
    maneuver_env_class = TrafficManeuverEnv

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = self.base.goal_config['traffic_reward']

    def set_reward_weights(self, weights):
        """Replace all reward weights (a curriculum's reward switch). Takes effect from the next step."""
        if set(weights) != set(COMPONENTS):
            raise ValueError(f'Need exactly the weights {sorted(COMPONENTS)}, got {sorted(weights)}.')
        self.weights = dict(weights)
        self.base.goal_config['traffic_reward'] = self.weights

    def reset(self, *, seed=None, options=None):
        if seed is not None or not hasattr(self, 'target_rng'):
            self.target_rng = np.random.default_rng(None if seed is None else np.random.SeedSequence([seed, 5081]))
        self.previous_target = None
        self.totals = dict.fromkeys(COMPONENTS, 0.0)
        if seed is not None or not hasattr(self, 'check_rng'):
            self.check_rng = np.random.default_rng(None if seed is None else np.random.SeedSequence([seed, 7211]))
        self.owed, self.scene_redraws, self.infeasible_rejected = [], 0, 0
        self.feasibility_checks, self.check_decisions, self.unchecked_tasks = 0, 0, 0
        self._skip_check = False
        return super().reset(seed=seed, options=options)

    def _observation(self):
        observation = super()._observation()
        observation['task_budget'][0] = 0.0  # Share of the six tasks done: there is no fixed number any more.
        if self.base.scenario.get('hide_guidance'):
            observation['navigation'][list(GUIDANCE)] = 0.0
        if self.base.scenario.get('hide_hints'):
            observation['navigation'][list(HINTS)] = 0.0
        return observation

    def step(self, action):
        if self._finished:
            raise gym.error.ResetNeeded('Call reset before stepping a finished episode.')
        base = self.base
        _, done, crash, lost, inside, violation = base.advance(action)
        elapsed = float(base.highway.time) - self.task_started_at
        timeout = not (done or crash or lost) and elapsed >= self.timeout - 1e-9
        distance = self.distance if lost else base.distance_to_goal()
        components = reward_components(self.weights, done=done, crash=crash, timeout=timeout, violation=violation,
                                       in_goal=inside, gained=self.distance - distance, risk=crash_risk(base))
        self.distance = distance
        for name, value in components.items():
            self.totals[name] += value
        info = {'is_success': done, 'is_collision': crash, 'is_timeout': timeout, 'is_route_violation': violation,
                'reward_components': components, 'completed_task': None}
        if done:
            info['completed_task'] = {**self.draws[-1], 'task_seconds': elapsed}
            self.history.append(info['completed_task'])
            self.task_index += 1
        self._finished = crash or timeout
        if self._finished:
            base.status = 'COLLISION' if crash else 'TASK TIMED OUT'
            info.update(episode_reward_components=dict(self.totals), completed_tasks=self.task_index,
                        sampled_tasks=list(self.draws), elapsed_time=float(base.highway.time),
                        failed_task=self.draws[-1]['slot'], termination_reason=base.status,
                        sampler={'owed': list(self.owed), 'scene_redraws': self.scene_redraws,
                                 'infeasible_rejected': self.infeasible_rejected,
                                 'feasibility_checks': self.feasibility_checks, 'check_decisions': self.check_decisions,
                                 'unchecked_tasks': self.unchecked_tasks})
        else:
            base.keep_traffic_near()
            if done or lost:
                self._draw()
            elif violation and base.static_waypoint is not None:
                # A missed point cannot be reached any more: put it ahead again, in the same lane. The clock runs on.
                distance = self.waypoint_rng.uniform(*self.settings['static_waypoint']['distance_range'])
                base.static_waypoint[0] = base.highway.vehicle.position[0] + distance
                base._update_goal()
                self.distance = base.distance_to_goal()
        # A timeout is a real ending (the time left is an input), so it is not a truncation.
        observation = None if getattr(self, '_is_check_copy', False) else self._observation()
        return observation, float(sum(components.values())), self._finished, False, info

    def _choose(self):
        """(wanted task, task used, car). If no car can host the wanted task, try the others in random order."""
        if self.task_rng.random() < self.static_probability:
            return 'static', 'static', None
        order = [TASKS[i] for i in self.task_rng.permutation(len(TASKS))]
        open_road = self.base.open_road()
        for slot in order:
            cars = [car for car in self.base.traffic if self.base.can_host(car, slot, open_road)]
            if cars:
                return order[0], slot, cars[int(self.target_rng.integers(len(cars)))]
        return order[0], 'static', None

    def _draw(self):
        scripted = type(self)._choose is not TrafficSequenceEnv._choose  # overtake_all, scenarios, fixed_vs_moving
        if scripted or self.base.scenario['task_choice'] == 'substitute':
            # Scripted task orders keep their own choice; 'substitute' is the first version of the random draw.
            wanted, slot, car = self._choose()
            self._install(slot, car)
            self._record(wanted, slot, car, checked=None)
            return
        if not self.draws:
            self._draw_first()
            return
        # Mid-episode the traffic cannot be redrawn. A drawn task that no car can host now is owed: it is offered first
        # at the next draws, so the shares of all served tasks stay those of the distribution.
        for attempt in range(self.MAX_DRAWS):
            if attempt == self.CHECKED_DRAWS:
                # From here no task passed the check: ego is probably in a state no driver gets out of (an unavoidable
                # crash). The task is placed without the check and marked, so the reward stays honest.
                self._skip_check = True
                self.unchecked_tasks += 1
            slot = car = None
            for task in list(self.owed):
                host = self._host(task)
                if host is not False:
                    self.owed.remove(task)
                    slot, car = task, host
                    break
            if slot is None:
                task = self._sample_task()
                host = self._host(task)
                if host is False:
                    self.owed.append(task)
                    continue
                slot, car = task, host
            checked = self.check_feasible
            self._skip_check = False
            self._install(slot, car)
            self._record(slot, slot, car, checked=checked)
            return
        raise RuntimeError(f'No car could host any task in {self.MAX_DRAWS} draws.')

    CHECKED_DRAWS = 12
    MAX_DRAWS = 50

    def _draw_first(self):
        """The first task: draw it, then redraw the traffic and ego's start until a car can host it."""
        base = self.base
        task = self._sample_task()
        for attempt in range(self.MAX_DRAWS):
            if attempt:
                base._configure_traffic(keep_plan=True)
                base._generate_goal(None)
                self.vehicle_registry = dict(enumerate(base.highway.road.vehicles))
                self.scene_redraws += 1
            car = self._host(task)
            if car is not False:
                self._install(task, car)
                self._record(task, task, car, checked=self.check_feasible)
                return
        raise RuntimeError(f'No scene could host {task} in {self.MAX_DRAWS} tries.')

    @property
    def check_feasible(self):
        return (bool(self.base.scenario['check_feasible']) and not getattr(self, '_is_check_copy', False)
                and not getattr(self, '_skip_check', False))

    def _sample_task(self):
        """20% STATIC, else one of the six relative tasks with equal chance, independent of the traffic."""
        if self.task_rng.random() < self.static_probability:
            return 'static'
        return TASKS[int(self.task_rng.integers(len(TASKS)))]

    def _host(self, task):
        """A car for `task` (None for STATIC), or False. Candidates are tried in random order, so the car is uniform
        among those that pass; with check_feasible a scripted driver must finish the task on a copy of the world."""
        base = self.base
        if task == 'static':
            candidates = [None]
        else:
            open_road = base.open_road()
            candidates = [car for car in base.traffic if base.can_host(car, task, open_road)]
            candidates = [candidates[i] for i in self.target_rng.permutation(len(candidates))]
        for car in candidates:
            if not self.check_feasible or self._finishable(task, car):
                return car
            self.infeasible_rejected += 1
        return False

    def _finishable(self, task, car):
        from traffic_tasks.check_achievable import finishable
        copy = deepcopy(self)
        copy._is_check_copy, copy._finished = True, False
        # The scripted driver reads the world, never the observation: skip building it (about a third of a step).
        copy.base.highway.observation_type.observe = _no_observation
        wrapper = copy.base.env
        while hasattr(wrapper, 'env'):  # gymnasium's one-time step check would flag the missing observation.
            if hasattr(wrapper, 'checked_step'):
                wrapper.checked_step = True
            wrapper = wrapper.env
        index = None if car is None else self.base.highway.road.vehicles.index(car)
        copy._install(task, None if index is None else copy.base.highway.road.vehicles[index])
        copy._record(task, task, None if index is None else copy.base.highway.road.vehicles[index], checked=None)
        self.feasibility_checks += 1
        result = finishable(copy, self.base.scenario['check_searches'], self.check_rng)
        self.check_decisions += result['decisions']
        return result['done']

    def _install(self, slot, car):
        base, ego = self.base, self.base.highway.vehicle
        if car is not None:
            # The old target becomes ordinary traffic again; a STATIC task keeps it as reference.
            base.anchor.enable_lane_change = base.scenario['lane_changes']
            base.anchor = car
            base.anchor_id = base.highway.road.vehicles.index(car)
        if base.scenario['restart_origin']:
            base.episode_origin = np.array([ego.position[0], 0.0])
        self._activate(StaticWaypointTask() if car is None else RelativeTask(base.anchor_id, slot))
        self.timeout = time_limit(base.scenario, base.distance_to_goal())  # Farther goals get more time.
        self.distance = base.distance_to_goal()

    def _record(self, wanted, slot, car, checked):
        base, ego = self.base, self.base.highway.vehicle
        self.draws.append({
            'task_index': len(self.draws), 'slot': slot, 'wanted_slot': wanted,
            'car_id': None if car is None else base.anchor_id,
            'same_car': None if car is None or self.previous_target is None else car is self.previous_target,
            'car_gap': None if car is None else float(car.position[0] - ego.position[0]),
            'car_speed': None if car is None else float(car.speed), 'goal_distance': self.distance,
            'time_limit': self.timeout, 'cars': len(base.traffic), 'started_at': self.task_started_at,
            'deadline': self.task_started_at + self.timeout,
            'goal_type': 'static' if car is None else 'dynamic',
            'goal_position_at_activation': base.goal_position.tolist(),
            'checked_feasible': checked, 'owed_after': list(getattr(self, 'owed', []))})
        if car is not None:
            self.previous_target = car


def _no_observation():
    return None


def make_env(reward=None, scenario=None, **kwargs):
    return TrafficSequenceEnv(load_configuration(reward=reward, scenario=scenario), **kwargs)
