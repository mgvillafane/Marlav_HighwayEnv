"""Real-simulator checks for goal handoffs, IDs, failures, rewards and PPO use."""
from copy import deepcopy
import unittest

import gymnasium as gym
import numpy as np

from baseline_dynamic_waypoint.config import (
    ENV_CONFIG, GOAL_CONFIG, REWARD_WEIGHTS, SINGLE_CAR_ENV_CONFIG, SINGLE_CAR_GOAL_CONFIG,
    REWARD_PROFILES, REWARD_GOAL_OVERRIDES,
)
from baseline_dynamic_waypoint.environment import DynamicGoalHighwayEnv
from baseline_dynamic_waypoint.single_car import make_single_car_env
from task_wrapper import RelativeTask, SequentialTaskWrapper


class SequenceTests(unittest.TestCase):
    def make_env(self, tasks=None, *, duration=10.0, context=True, guided=False, multi=False, committed=False):
        cfg = deepcopy(ENV_CONFIG if multi else SINGLE_CAR_ENV_CONFIG)
        cfg.update(initial_lane_id=1, traffic_speed_range=[15.0, 15.0], duration=duration,
                   randomize_traffic_lane=False, randomize_traffic_speed=False)
        goal = deepcopy(GOAL_CONFIG if multi else SINGLE_CAR_GOAL_CONFIG)
        goal.update(hold_seconds=0.2, hold_grace_seconds=0.0)
        weights = deepcopy(REWARD_WEIGHTS)
        if multi:
            cfg["vehicles_count"] = 2
            base = DynamicGoalHighwayEnv(env_config=cfg, goal_config=goal, reward_weights=weights)
        else:
            if guided:
                goal.update(deepcopy(REWARD_GOAL_OVERRIDES["maneuver_side10"]))
                weights = deepcopy(REWARD_PROFILES["maneuver_side10"])
            if committed:
                cfg["complete_lane_changes"] = True
            base = make_single_car_env(env_config=cfg, goal_config=goal, reward_weights=weights)
        env = SequentialTaskWrapper(base, tasks or [RelativeTask(1, "back"), RelativeTask(1, "left"),
                                                  RelativeTask(1, "front")], include_task_context=context)
        self.addCleanup(env.close)
        return env

    def place_in_goal(self, env):
        base, ego = env.base, env.base.highway.vehicle
        ego.position = base.goal_position.copy()
        ego.heading = 0.0
        ego.speed = ego.target_speed = base.anchor.speed
        ego.speed_index = ego.speed_to_index(ego.speed)
        ego.on_state_update()
        ego.target_lane_index = ego.lane_index
        base.previous_distance = base.distance_to_goal()
        base.previous_shaping_errors = base.shaping_errors()

    def complete_stage(self, env):
        self.place_in_goal(env)
        for _ in range(env.base.hold_required):
            result = env.step(1)
        self.assertTrue(result[4]["task_completed"])
        return result

    def test_completion_is_ordered_without_reset_and_returns_the_new_goal(self):
        env = self.make_env()
        observation, info = env.reset(seed=7)
        world, ego, anchor = env.base.highway.road, env.base.highway.vehicle, env.base.anchor
        origin = env.base.episode_origin.copy()
        self.assertEqual(info["vehicle_registry"][1]["car_id"], 1)
        for index, expected_slot in enumerate(("left", "front", None)):
            before_time = env.base.highway.time
            obs, reward, terminated, truncated, info = self.complete_stage(env)
            self.assertIs(env.base.highway.road, world)
            self.assertIs(env.base.highway.vehicle, ego)
            self.assertIs(env.base.anchor, anchor)
            np.testing.assert_array_equal(env.base.episode_origin, origin)
            self.assertGreater(env.base.highway.time, before_time)
            self.assertEqual(info["completed_tasks"], index + 1)
            self.assertEqual(terminated, expected_slot is None)
            self.assertFalse(truncated)
            self.assertEqual(info["is_success"], expected_slot is None)
            self.assertAlmostEqual(reward, sum(info["reward_components"].values()))
            self.assertEqual(info["reward_components"]["goal"], 50)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(int(obs["task_progress"].argmax()), index + 1)
            if expected_slot:
                self.assertEqual(info["slot"], expected_slot)
                self.assertEqual(info["hold_steps"], 0)
                self.assertEqual(obs["hold_progress"].item(), 0)
                self.assertEqual(int(obs["slot"].argmax()), ("front", "back", "left", "right").index(expected_slot))
                np.testing.assert_array_equal(info["goal_position"], env.base.goal_position)
        self.assertEqual(env.base.episode_totals["goal"], 150)
        self.assertEqual([item["slot"] for item in info["task_history"]], ["back", "left", "front"])
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(1)

    def test_goal_switch_does_not_create_a_progress_reward_jump(self):
        for guided in (False, True):
            with self.subTest(guided=guided):
                env = self.make_env(guided=guided)
                env.reset(seed=7)
                self.complete_stage(env)
                base = env.base
                self.assertAlmostEqual(base.previous_distance, base.distance_to_goal())
                self.assertEqual(base.previous_shaping_errors, base.shaping_errors())
                _, reward, _, _, info = env.step(1)
                self.assertAlmostEqual(info["reward_components"]["progress"], 0, places=6)
                if guided:
                    self.assertAlmostEqual(info["reward_components"]["route_progress"], 0, places=6)
                self.assertAlmostEqual(reward, sum(info["reward_components"].values()))

    def test_speed_and_hold_requirements_gate_the_next_stage(self):
        env = self.make_env()
        env.reset(seed=7)
        self.place_in_goal(env)
        ego = env.base.highway.vehicle
        ego.speed = ego.target_speed = env.base.anchor.speed + 4
        _, _, terminated, _, info = env.step(1)
        self.assertFalse(terminated)
        self.assertEqual(info["completed_tasks"], 0)
        self.assertEqual(info["hold_steps"], 0)
        self.place_in_goal(env)
        _, _, _, _, info = env.step(1)
        self.assertFalse(info["task_completed"])
        self.assertEqual(info["hold_steps"], 1)
        self.assertEqual(info["task_index"], 0)

    def test_neither_waiting_nor_reset_grants_a_free_stage(self):
        env = self.make_env()
        env.reset(seed=7)
        _, _, _, _, info = env.step(1)
        self.assertEqual(info["task_index"], 0)
        self.complete_stage(env)
        obs, info = env.reset(seed=7)
        self.assertEqual(info["completed_tasks"], 0)
        self.assertEqual(info["slot"], "back")
        self.assertEqual(obs["task_progress"].tolist(), [1, 0, 0, 0])
        self.assertEqual(env.base.episode_totals["goal"], 0)

    def test_car_ids_survive_road_list_reordering_and_target_changes(self):
        env = self.make_env([RelativeTask(1, "back"), RelativeTask(2, "back")], multi=True)
        env.reset(seed=7)
        first, second = env.vehicle_registry[1], env.vehicle_registry[2]
        # Separate the test targets so deliberately placing ego in a goal is safe.
        second.position[0] = first.position[0] + 200
        second.on_state_update()
        env.base.highway.road.vehicles.reverse()
        self.complete_stage(env)
        self.assertIs(env.base.anchor, second)
        self.assertEqual(env.base.anchor_id, 2)
        self.assertIs(env.vehicle_registry[1], first)
        self.assertNotEqual(env.base.highway.road.vehicles.index(second), 2)

    def test_invalid_ids_and_offroad_slots_fail_at_reset(self):
        for task in (RelativeTask(0, "back"), RelativeTask(99, "front")):
            with self.subTest(task=task), self.assertRaises(ValueError):
                self.make_env([task]).reset(seed=7)
        env = self.make_env([RelativeTask(1, "left")])
        env.base.env_config["initial_lane_id"] = 0
        env.base.highway.config["initial_lane_id"] = 0
        with self.assertRaisesRegex(ValueError, "off the road"):
            env.reset(seed=7)

    def test_side_choice_selects_a_legal_lane_and_is_deterministic(self):
        env = self.make_env([RelativeTask(1, "left_or_right")])
        for lane, expected in ((0, "right"), (1, "left"), (2, "left")):
            env.base.highway.config["initial_lane_id"] = lane
            env.base.env_config["initial_lane_id"] = lane
            _, info = env.reset(seed=7)
            self.assertEqual(info["active_task"]["resolved_slot"], expected)

    def test_collision_overrides_completion(self):
        env = self.make_env()
        env.reset(seed=7)
        self.place_in_goal(env)
        env.base.highway.vehicle.crashed = True
        _, _, terminated, truncated, info = env.step(1)
        self.assertTrue(terminated)
        self.assertFalse(truncated or info["is_success"] or info["task_completed"])
        self.assertTrue(info["is_collision"])
        self.assertEqual(info["task_index"], 0)

    def test_lost_active_target_truncates_without_advancing(self):
        env = self.make_env()
        env.reset(seed=7)
        env.base.highway.road.vehicles.remove(env.base.anchor)
        _, _, terminated, truncated, info = env.step(1)
        self.assertTrue(truncated and info["is_anchor_lost"])
        self.assertFalse(terminated or info["is_success"] or info["task_completed"])

    def test_lost_future_target_never_rebinds_to_a_different_car(self):
        env = self.make_env([RelativeTask(1, "back"), RelativeTask(2, "back")], multi=True)
        env.reset(seed=7)
        env.base.highway.road.vehicles.remove(env.vehicle_registry[2])
        _, _, terminated, truncated, info = self.complete_stage(env)
        self.assertTrue(truncated and info["is_anchor_lost"])
        self.assertFalse(terminated or info["is_success"])
        self.assertIn("Target car 2", info["task_failure"])
        self.assertEqual(info["completed_tasks"], 1)

    def test_deadline_is_not_extended_by_intermediate_success(self):
        env = self.make_env([RelativeTask(1, "back", 0.3), RelativeTask(1, "left")], duration=0.3)
        env.base.reward_weights["timeout"] = 10.0
        env.reset(seed=7)
        _, reward, terminated, truncated, info = self.complete_stage(env)
        self.assertFalse(terminated or info["is_success"])
        self.assertTrue(truncated and info["is_timeout"])
        self.assertEqual(info["completed_tasks"], 1)
        self.assertEqual(info["reward_components"]["timeout"], -10)
        self.assertAlmostEqual(reward, sum(info["reward_components"].values()))

    def test_final_success_can_win_at_the_deadline(self):
        env = self.make_env([RelativeTask(1, "back", 0.3)], duration=0.3)
        env.reset(seed=7)
        _, _, terminated, truncated, info = self.complete_stage(env)
        self.assertTrue(terminated and info["is_success"])
        self.assertFalse(truncated)

    def test_committed_lane_environment_can_also_advance_goals(self):
        env = self.make_env(committed=True)
        env.reset(seed=7)
        _, _, terminated, truncated, info = self.complete_stage(env)
        self.assertEqual(info["task_index"], 1)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["internal_steps"], 1)
        self.assertEqual(info["episode_policy_decisions"], 2)
        self.assertEqual(info["episode_physics_steps"], 2)

    def test_compatibility_mode_preserves_the_pretrained_policy_input_layout(self):
        env = self.make_env(context=False, guided=True)
        obs, _ = env.reset(seed=7)
        self.assertEqual(set(obs), set(env.base.observation_space.spaces))
        self.assertEqual(sum(value.size for value in obs.values()), 69)
        self.assertTrue(env.observation_space.contains(obs))

    def test_task_validation_and_step_before_reset(self):
        for car_id, slot, hold in ((True, "back", None), (-1, "back", None),
                                   (1, "fly", None), (1, "back", 0), (1, "back", float("nan")),
                                   (1, "back", "0.5")):
            with self.subTest(car_id=car_id, slot=slot, hold=hold), self.assertRaises(ValueError):
                RelativeTask(car_id, slot, hold)
        env = self.make_env()
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(1)
        with self.assertRaisesRegex(ValueError, "conflict"):
            env.reset(options={"slot": "front"})

    def test_restricted_environments_keep_their_enabled_goal_contract(self):
        env = self.make_env([RelativeTask(1, "front")])
        env.base.goal_config.update(enabled_slots=["front"], sampled_slots=["front"])
        _, info = env.reset(seed=7)
        self.assertEqual(info["slot"], "front")
        self.assertEqual(info["initial_scenario"]["slot"], "front")
        rejected = self.make_env([RelativeTask(1, "left")])
        rejected.base.goal_config.update(enabled_slots=["back"], sampled_slots=["back"])
        with self.assertRaisesRegex(ValueError, "disabled"):
            rejected.reset(seed=7)

    def test_reaching_a_future_slot_does_not_skip_the_current_task(self):
        env = self.make_env()
        env.reset(seed=7)
        base, ego = env.base, env.base.highway.vehicle
        ego.position = base.anchor.position + np.array([base.goal_config["slot_offsets"]["front"], 0.0])
        ego.speed = ego.target_speed = base.anchor.speed
        ego.on_state_update()
        ego.target_lane_index = ego.lane_index
        for _ in range(5):
            _, _, _, _, info = env.step(1)
            self.assertFalse(info["is_success"] or info["task_completed"])
            self.assertEqual(info["task_index"], 0)

    def test_gym_contract_and_short_ppo_training(self):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        torch.set_num_threads(1)
        env = self.make_env()
        check_env(env, warn=True)
        model = PPO("MultiInputPolicy", env, n_steps=8, batch_size=8, n_epochs=1,
                    policy_kwargs={"net_arch": {"pi": [16], "vf": [16]}}, device="cpu", seed=7)
        model.learn(total_timesteps=16)
        obs, _ = env.reset(seed=7)
        action, _ = model.predict(obs, deterministic=True)
        self.assertTrue(env.action_space.contains(action))


if __name__ == "__main__":
    unittest.main()
