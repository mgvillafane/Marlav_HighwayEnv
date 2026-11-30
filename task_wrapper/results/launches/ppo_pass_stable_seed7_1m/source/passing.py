"""Side-constrained passing goals, using unchanged driving actions and physics."""
from copy import deepcopy

from gymnasium import spaces
import numpy as np

from baseline_dynamic_waypoint.maneuver_guidance import ManeuverGuidanceEnv
from task_wrapper import RelativeTask, SequentialTaskWrapper
from task_wrapper.experiment import sampling_goal_options


class PassingManeuverEnv(ManeuverGuidanceEnv):
    """PASS means clear the car in the selected adjacent lane, not match its speed.

    Leaving that lane during PASS ends the episode with a route-violation penalty.
    Commands are never masked or replaced. Other slot tasks keep their old rules.
    """

    def __init__(self, render_mode=None, **configuration):
        self.relative_task = None
        self.pass_lane_index = None
        self.route_failed = False
        configuration = deepcopy(configuration)
        settings = configuration["goal_config"].get("pass_task", {})
        self.pass_conditioning = settings.get("conditioning", "side")
        self.route_penalty = settings.get("route_penalty", configuration["reward_weights"]["collision"])
        configuration["reward_weights"]["route_violation"] = self.route_penalty
        super().__init__(render_mode=render_mode, **configuration)

    def reset(self, *, seed=None, options=None):
        self.relative_task = None
        self.pass_lane_index = None
        self.route_failed = False
        return super().reset(seed=seed, options=options)

    @property
    def passing(self):
        return self.relative_task is not None and self.relative_task.is_pass

    def set_relative_task(self, task):
        self.relative_task = task
        self.pass_lane_index = None
        if task.is_pass:
            start, end, lane = self.anchor.lane_index
            self.pass_lane_index = (start, end, lane + (-1 if task.slot == "pass_left" else 1))
            self.slot = task.slot.removeprefix("pass_") if self.pass_conditioning == "side" else "front"

    def pass_state(self):
        lane = self.highway.road.network.get_lane(self.anchor.lane_index)
        lead = lane.local_coordinates(self.highway.vehicle.position)[0] - lane.local_coordinates(self.anchor.position)[0]
        across = 0.0
        if self.pass_lane_index is not None:
            across = self.highway.road.network.get_lane(self.pass_lane_index).local_coordinates(self.highway.vehicle.position)[1]
        return float(lead), float(across)

    def _slot_lane(self):
        if self.passing:
            lane = self.highway.road.network.get_lane(self.pass_lane_index)
            s = lane.local_coordinates(self.anchor.position)[0]
            return self.pass_lane_index, s + self.relative_task.pass_clearance + self.goal_config["radius"]
        return super()._slot_lane()

    def in_slot(self):
        if self.passing:
            lead, across = self.pass_state()
            return bool(lead >= self.relative_task.pass_clearance and abs(across) < self.goal_config["lateral_tolerance"])
        return super().in_slot()

    def navigation_state(self):
        state = super().navigation_state()
        if self.passing:
            settings = self.goal_config["maneuver_guidance"]
            _, across = self.pass_state()
            state["lateral"] = -across
            state["merge_fraction"] = 0.0
            state["route_cost"] = (settings.get("route_longitudinal_weight", 1.0) * abs(state["longitudinal"])
                                   + settings["route_lateral_weight"] * abs(across)
                                   + settings["route_speed_weight"] * abs(state["speed_error"]))
            state["tracking_error"] = (0.4 * min(1.0, abs(across) / settings["lateral_scale"])
                                       + 0.25 * min(1.0, abs(state["longitudinal"]) / settings["longitudinal_scale"])
                                       + 0.25 * min(1.0, abs(state["speed_error"]) / settings["speed_scale"])
                                       + 0.1 * state["collision_risk"])
        return state

    def _info(self, success, collision, timeout, anchor_lost=False):
        info = super()._info(success, collision, timeout, anchor_lost)
        info["is_route_violation"] = self.route_failed
        return info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        violation = (self.passing and not (terminated or truncated)
                     and abs(self.pass_state()[1]) >= self.goal_config["lateral_tolerance"])
        penalty = -float(self.route_penalty) if violation else 0.0
        self.last_components["route_violation"] = penalty
        self.episode_totals["route_violation"] += penalty
        if violation:
            self.route_failed = True
            terminated = True
            self.status = "PASS ROUTE VIOLATION"
            info.update(is_success=False, is_route_violation=True, termination_reason=self.status)
        info.update(reward_components=dict(self.last_components), episode_reward_components=dict(self.episode_totals))
        return obs, float(reward + penalty), terminated, truncated, info


class PassingScenarioEnv(PassingManeuverEnv):
    def _generate_goal(self, options):
        super()._generate_goal(sampling_goal_options(self, options))


class PassingSequenceEnv(SequentialTaskWrapper):
    def __init__(self, configuration, *, render_mode=None, fast_observation=True):
        self.pass_settings = deepcopy(configuration["goal_config"].get("pass_task", {}))
        base = PassingScenarioEnv(render_mode=render_mode, **configuration)
        if fast_observation:
            from baseline_DQN.fast_observation import enable_fast_observation
            enable_fast_observation(base)
        super().__init__(base, self._placeholder_plan(), include_task_context=True)
        self.observation_space = spaces.Dict({**self.observation_space.spaces,
                                               "passing_route": spaces.Box(0, 1, (2,), np.float32)})

    @staticmethod
    def _placeholder_plan():
        return (RelativeTask(1, "back"), RelativeTask(1, "left_or_right"),
                RelativeTask(1, "front"), RelativeTask(1, "front"))

    def reset(self, *, seed=None, options=None):
        self.tasks = self._placeholder_plan()
        obs, info = super().reset(seed=seed, options=options)
        side = self.base.passing_side
        clearance = self.pass_settings.get("clearance", 15.0)
        self.tasks = (RelativeTask(1, "back"), RelativeTask(1, side),
                      RelativeTask(1, "pass_" + side, pass_clearance=clearance), RelativeTask(1, "front"))
        return obs, info

    def _observation(self, observation=None):
        obs = super()._observation(observation)
        obs["passing_route"] = np.array([self.base.passing_side == "left", self.base.passing_side == "right"], dtype=np.float32)
        return obs

    def _info(self, info, **kwargs):
        info = super()._info(info, **kwargs)
        info["planned_side"] = self.base.passing_side
        return info
