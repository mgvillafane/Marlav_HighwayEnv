"""The single-car, one-goal HighwayEnv task with MetaDrive's reward and observation as options."""
from gymnasium import spaces
import numpy as np

from baseline_dynamic_waypoint.maneuver_guidance import ManeuverGuidanceEnv
from crosscheck import metadrive_observation
from crosscheck.setups import DECISIONS_PER_EPISODE

OBSERVATIONS = ("highway69", "nonav", "native161")
REWARDS = ("weights", "metadrive_h")

# MetaDrive reward H (week_2026-11-29/dw_stage/stage_env.py, method "H").
LATERAL_WEIGHT = 3.0    # Sideways metres count three times in the progress distance.
PROGRESS_CLIP = 2.0     # Metres per decision.
NEAR_BONUS = 0.3        # Per decision near the goal, scaled by the share of success checks met.
NEAR_DISTANCE = 5.0     # Metres along the lane.
SUCCESS, CRASH = 10.0, 5.0


class CrosscheckEnv(ManeuverGuidanceEnv):
    """Same road, car, goals, actions and success test as `base`; goal_config["crosscheck"] picks the rest."""

    def __init__(self, render_mode=None, env_config=None, goal_config=None, reward_weights=None):
        self.decisions, self.heading_before, self.native_start = 0, 0.0, np.zeros(2)
        super().__init__(render_mode=render_mode, env_config=env_config, goal_config=goal_config,
                         reward_weights=reward_weights)
        if self.observation_mode == "native161":
            size = len(metadrive_observation.FEATURES)
            self.observation_space = spaces.Dict({"state": spaces.Box(-1.0, 1.0, (size,), np.float32)})

    def _validate_config(self):
        super()._validate_config()
        choice = self.goal_config["crosscheck"]
        self.observation_mode, self.reward_mode = choice["observation"], choice["reward"]
        if self.observation_mode not in OBSERVATIONS or self.reward_mode not in REWARDS:
            raise ValueError(f"Unknown crosscheck options: {choice}.")
        if self.reward_mode == "metadrive_h" and any(self.reward_weights.values()):
            raise ValueError("MetaDrive reward H replaces the HighwayEnv reward: all weights must be 0.")
        if round(self.env_config["duration"] * self.env_config["policy_frequency"]) != DECISIONS_PER_EPISODE:
            raise ValueError("DECISIONS_PER_EPISODE does not match the episode length.")

    def set_reward_weights(self, weights):
        """Used by the success-first setup to add the costs halfway through training."""
        if set(weights) != set(self.reward_weights):
            raise ValueError("The new reward must name the same terms.")
        self.reward_weights = dict(weights)

    def _generate_goal(self, options):
        self.decisions, self.heading_before = 0, self.highway.vehicle.heading
        self.native_start = np.array([0.0, -self.highway.vehicle.position[1]])
        super()._generate_goal(options)

    def _observation(self, raw):
        if self.observation_mode == "native161":
            return {"state": metadrive_observation.observe(self, self.heading_before)}
        observation = super()._observation(raw)
        if self.observation_mode == "nonav":
            observation["navigation"] = np.zeros_like(observation["navigation"])
        return observation

    def step(self, action):
        ego = self.highway.vehicle
        position_before, self.heading_before = ego.position.copy(), ego.heading
        self.decisions += 1
        observation, reward, terminated, truncated, info = super().step(action)
        if self.reward_mode == "metadrive_h":
            self.last_components = self.metadrive_reward(position_before, info["is_success"], info["is_collision"])
            for name, value in self.last_components.items():
                self.episode_totals[name] = self.episode_totals.get(name, 0.0) + value
            reward = float(sum(self.last_components.values()))
            info.update(reward_components=dict(self.last_components),
                        episode_reward_components=dict(self.episode_totals))
        return observation, reward, terminated, truncated, info

    def metadrive_reward(self, position_before, success, collision):
        lane = self.highway.road.network.get_lane(self.slot_lane_index)
        goal_s = lane.local_coordinates(self.goal_position)[0]

        def weighted_distance(position):
            along, across = lane.local_coordinates(position)
            return np.hypot(along - goal_s, LATERAL_WEIGHT * across)

        # Both distances use the goal's current position: only the ego's own motion is paid.
        ego = self.highway.vehicle
        progress = np.clip(weighted_distance(position_before) - weighted_distance(ego.position),
                           -PROGRESS_CLIP, PROGRESS_CLIP)
        along, across = (abs(value) for value in self.slot_error())
        checks = (along < self.goal_config["radius"], across < self.goal_config["lateral_tolerance"],
                  abs(ego.speed - self.anchor.speed) <= self.goal_config["speed_tolerance"])
        near = along <= NEAR_DISTANCE and across <= self.goal_config["maneuver_guidance"]["lane_width"]
        # Success also pays what following the car until the time limit would still have earned.
        remaining = max(0, DECISIONS_PER_EPISODE - self.decisions)
        follow = remaining * (self.anchor.speed / self.env_config["policy_frequency"] + NEAR_BONUS)
        return {"md_progress": float(progress), "md_near_bonus": NEAR_BONUS * float(np.mean(checks)) * near,
                "md_success": (SUCCESS + follow) * float(success), "md_crash": -CRASH * float(collision)}
