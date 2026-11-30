"""Advance moving-car goals without resetting the highway between stages."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from baseline_dynamic_waypoint.config import SLOTS
from baseline_dynamic_waypoint.environment import DynamicGoalHighwayEnv


@dataclass(frozen=True)
class RelativeTask:
    """Reach a slot of car_id; IDs are road.vehicles indices captured at reset.

    left_or_right chooses the nearest on-road side at activation (ties go left).
    hold_seconds=None inherits the wrapped environment's completion criterion.
    """

    car_id: int
    slot: str
    hold_seconds: float | None = None
    pass_clearance: float = 15.0

    @property
    def is_pass(self):
        return self.slot in ("pass_left", "pass_right")

    def __post_init__(self):
        if isinstance(self.car_id, bool) or not isinstance(self.car_id, Integral) or self.car_id < 0:
            raise ValueError("car_id must be a nonnegative integer from the reset vehicle registry.")
        if self.slot not in (*SLOTS, "left_or_right", "pass_left", "pass_right"):
            raise ValueError("slot must be front, back, left, right, left_or_right, pass_left or pass_right.")
        if self.hold_seconds is not None and (
                isinstance(self.hold_seconds, bool) or not isinstance(self.hold_seconds, Real)
                or not math.isfinite(self.hold_seconds)
                or self.hold_seconds <= 0):
            raise ValueError("hold_seconds must be finite and positive.")
        object.__setattr__(self, "car_id", int(self.car_id))
        if (isinstance(self.pass_clearance, bool) or not isinstance(self.pass_clearance, Real)
                or not math.isfinite(self.pass_clearance) or self.pass_clearance <= 0):
            raise ValueError("pass_clearance must be finite and positive.")
        if self.hold_seconds is not None:
            object.__setattr__(self, "hold_seconds", float(self.hold_seconds))


class SequentialTaskWrapper(gym.Wrapper):
    """A fixed ordered plan; only the final stage terminates with is_success=True.

    Wrap a DynamicGoalHighwayEnv or one of its single-car subclasses directly;
    put Monitor/vector/auto-reset wrappers outside this wrapper. Ordinary stage
    rewards are retained, including one success bonus per completed stage.
    include_task_context adds a stage one-hot (plus a completion position) for
    training. Disable it to reuse an existing goal-conditioned policy unchanged.
    """

    def __init__(self, env, tasks, *, include_task_context=True):
        if not isinstance(env, DynamicGoalHighwayEnv):
            raise TypeError("Wrap a DynamicGoalHighwayEnv directly, before Monitor or vector wrappers.")
        super().__init__(env)
        self.tasks = tuple(task if isinstance(task, RelativeTask) else RelativeTask(**task) for task in tasks)
        if not self.tasks:
            raise ValueError("A task sequence must contain at least one task.")
        if any(task.is_pass for task in self.tasks) and not hasattr(env, "set_relative_task"):
            raise TypeError("PASS tasks require task_wrapper.passing.PassingManeuverEnv.")
        self.base = env
        self.include_task_context = include_task_context
        if include_task_context:
            self.observation_space = spaces.Dict({
                **env.observation_space.spaces,
                "task_progress": spaces.Box(0, 1, (len(self.tasks) + 1,), np.float32),
            })
        self.default_hold_seconds = env.goal_config["hold_seconds"]
        self.task_index = 0
        self.history = []
        self.vehicle_registry = {}
        self.resolved_slot = None
        self._finished = True
        self.controller_label = "Goal-conditioned controller"

    @property
    def current_task(self):
        return self.tasks[self.task_index] if self.task_index < len(self.tasks) else None

    def _slot_for(self, task, target):
        if task.is_pass:
            side = task.slot.removeprefix("pass_")
            self._slot_for(RelativeTask(task.car_id, side), target)
            return task.slot
        lane_id = int(target.lane_index[2])
        enabled = self.base.goal_config.get("enabled_slots", SLOTS)
        if task.slot != "left_or_right" and task.slot not in enabled:
            raise ValueError(f"Slot {task.slot} is disabled by the wrapped environment.")
        valid = [slot for slot in SLOTS if (slot != "left" or lane_id > 0)
                 and (slot != "right" or lane_id < self.base.env_config["lanes_count"] - 1)
                 and slot in enabled]
        if task.slot != "left_or_right":
            if task.slot not in valid:
                raise ValueError(f"Car {task.car_id}: {task.slot} is off the road in lane {lane_id}.")
            return task.slot
        sides = [slot for slot in ("left", "right") if slot in valid]
        if not sides:
            raise ValueError(f"Car {task.car_id} has no on-road side slot.")
        network, ego = self.base.highway.road.network, self.base.highway.vehicle
        start, end, _ = target.lane_index
        return min(sides, key=lambda slot: abs(network.get_lane(
            (start, end, lane_id + (-1 if slot == "left" else 1))).local_coordinates(ego.position)[1]))

    def _target(self, task):
        if task.car_id not in self.vehicle_registry:
            raise ValueError(f"Unknown car_id {task.car_id}; available IDs: {list(self.vehicle_registry)}.")
        target = self.vehicle_registry[task.car_id]
        if target is self.base.highway.vehicle:
            raise ValueError("A relative goal must target a traffic car, not ego.")
        return target

    def _activate(self):
        task = self.current_task
        target = self._target(task)
        if target not in self.base.highway.road.vehicles or target.crashed or not target.on_road:
            raise ValueError(f"Target car {task.car_id} is no longer available.")
        slot = self._slot_for(task, target)
        base = self.base
        # Match the original task's fixed-lane anchor contract. No car is moved.
        target.enable_lane_change = False
        target.target_lane_index = target.lane_index
        base.anchor, base.anchor_id, base.slot = target, int(task.car_id), "front" if task.is_pass else slot
        self.resolved_slot = slot
        if hasattr(base, "set_relative_task"):
            base.set_relative_task(task)
        hold = ((0.1 if task.is_pass else self.default_hold_seconds)
                if task.hold_seconds is None else task.hold_seconds)
        base.goal_config["hold_seconds"] = hold
        base.hold_required = max(1, round(hold * base.env_config["policy_frequency"]))
        base.hold_steps = base.hold_gap_steps = 0
        if hasattr(base, "front_side_reached"):
            base.front_side_reached = False
        base._update_goal()
        # Rebase every goal-dependent potential. Moving to a new target must not
        # itself generate progress reward on the following physics step.
        base.previous_distance = base.distance_to_goal()
        base.previous_shaping_errors = base.shaping_errors()
        base.status = "Driving"

    def _observation(self, observation=None):
        if observation is None:
            observation = self.base._observation(self.base.highway.observation_type.observe())
        if self.include_task_context:
            observation = dict(observation)
            observation["task_progress"] = np.eye(len(self.tasks) + 1, dtype=np.float32)[self.task_index]
        return observation

    def _info(self, info, *, completed=None, success=False):
        info = dict(info)
        task = self.current_task
        info.update(
            is_success=bool(success), sequence_success=bool(success),
            task_index=self.task_index, task_count=len(self.tasks),
            completed_tasks=len(self.history), task_completed=completed is not None,
            completed_task=deepcopy(completed), task_history=deepcopy(self.history),
            active_task=None if task is None else {
                **asdict(task), "resolved_slot": self.resolved_slot,
            },
            task_kind=self.resolved_slot,
        )
        return info

    def reset(self, *, seed=None, options=None):
        self._finished = True
        self.task_index, self.history, self.resolved_slot = 0, [], None
        self.vehicle_registry = {}
        options = {} if options is None else dict(options)
        if {"slot", "anchor_index"} & options.keys():
            raise ValueError("Specify goals in tasks using car_id; reset slot/anchor_index options conflict with the plan.")
        self.base.goal_config["hold_seconds"] = self.default_hold_seconds
        # BACK is valid in every lane when enabled. A restricted environment
        # otherwise uses its own sampler for this temporary initial goal.
        if "back" in self.base.goal_config.get("enabled_slots", SLOTS):
            options["slot"] = "back"
        _, initial_info = self.env.reset(seed=seed, options=options)
        self.vehicle_registry = dict(enumerate(self.base.highway.road.vehicles))
        for task in self.tasks:
            self._slot_for(task, self._target(task))  # Fail invalid plans at reset, not halfway through a run.
        self._activate()
        if hasattr(self.base, "initial_scenario"):
            self.base.initial_scenario["slot"] = self.base.slot
        self._finished = False
        initial_info.update(self.base._info(False, False, False))
        info = self._info(initial_info)
        info["vehicle_registry"] = [
            {"car_id": int(car_id), "is_ego": car is self.base.highway.vehicle,
             "lane": int(car.lane_index[2]), "position": car.position.tolist(), "speed": float(car.speed)}
            for car_id, car in self.vehicle_registry.items()
        ]
        if self.render_mode == "human":
            self.render()
        return self._observation(), info

    def step(self, action):
        if self._finished:
            raise gym.error.ResetNeeded("Call reset before stepping a new or finished task sequence.")
        observation, reward, terminated, truncated, info = self.env.step(action)
        collision = bool(info["is_collision"])
        lost = bool(info.get("is_anchor_lost", False))
        completed = None
        success = False
        if info["is_success"] and not (collision or lost):
            completed = {
                "task_index": self.task_index, "car_id": int(self.current_task.car_id),
                "slot": self.resolved_slot, "requested_slot": self.current_task.slot,
                "elapsed_time": float(info["elapsed_time"]),
                "hold_steps": int(info["hold_steps"]), "hold_required": int(info["hold_required"]),
                "ego_position": info["ego_position"].tolist(),
                "anchor_position": info["anchor_position"].tolist(),
                "goal_position": info["goal_position"].tolist(),
                "distance_to_goal": float(info["distance_to_goal"]),
                "ego_lead": float(self.base.highway.vehicle.position[0] - self.base.anchor.position[0]),
            }
            self.history.append(completed)
            self.task_index += 1
            success = self.task_index == len(self.tasks)
            if success:
                terminated, truncated = True, False
                self.base.status = "SEQUENCE COMPLETE"
                info["termination_reason"] = self.base.status
            else:
                # The base task lets success win over its native timeout. That
                # must not grant a new stage extra time past the episode deadline.
                deadline = self.base.highway.time >= self.base.highway.config["duration"] - 1e-9
                if deadline or truncated:
                    terminated, truncated = False, True
                    self.base.status = "TIMED OUT"
                    if not info["is_timeout"] and "timeout" in self.base.reward_weights:
                        penalty = -self.base.reward_weights["timeout"]
                        reward += penalty
                        self.base.last_components["timeout"] += penalty
                        self.base.episode_totals["timeout"] += penalty
                    info.update(self.base._info(False, False, True))
                else:
                    self.resolved_slot = None
                    try:
                        self._activate()
                    except ValueError as exc:
                        terminated, truncated = False, True
                        self.base.status = "TASK UNAVAILABLE"
                        info.update(self.base._info(False, False, False, anchor_lost=True))
                        info["task_failure"] = str(exc)
                    else:
                        terminated, truncated = False, False
                        # The returned state describes the NEW goal at the SAME
                        # physical instant. Reward still belongs to the completed step.
                        observation = self.base._observation(self.base.highway.observation_type.observe())
                        info.update(self.base._info(False, False, False))
                        if hasattr(self.base, "navigation_state"):
                            info["navigation_guidance"] = self.base.navigation_state()
                        if hasattr(self.base, "front_side_reached"):
                            info.update(front_side_reached=False, front_side_new=False)
        self._finished = bool(terminated or truncated)
        info = self._info(info, completed=completed, success=success)
        if self.render_mode == "human":
            self.render()
        return self._observation(observation), float(reward), bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode is None:
            return None
        from task_wrapper.rendering import TaskSequenceViewer
        if not isinstance(self.base.highway.viewer, TaskSequenceViewer):
            if self.base.highway.viewer is not None:
                self.base.highway.viewer.close()
            self.base.highway.viewer = TaskSequenceViewer(self.base.highway, self.base, self)
        return self.base.render()
