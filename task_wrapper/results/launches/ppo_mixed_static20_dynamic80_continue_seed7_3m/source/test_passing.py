"""PASS must clear the target on the selected side; verify training transfer too."""
import json
import unittest

import numpy as np

from task_wrapper.demo import DEFAULT_MODEL, ROOT
from task_wrapper.experiment import environment_configuration
from task_wrapper.passing import PassingSequenceEnv
from task_wrapper import RelativeTask


class PassingTests(unittest.TestCase):
    def make_env(self, side="left"):
        config = environment_configuration(json.loads(DEFAULT_MODEL.with_suffix(".json").read_text()))
        config["goal_config"]["pass_task"] = {"clearance": 15.0, "route_penalty": 50.0}
        config["env_config"].update(initial_lane_id=1, randomize_traffic_lane=False,
                                  randomize_traffic_speed=False, traffic_speed_range=[15.0, 15.0])
        env = PassingSequenceEnv(config)
        self.addCleanup(env.close)
        env.reset(seed=7, options={"passing_side": side})
        return env

    def place(self, env, lead, lane, speed=15.0):
        base, ego = env.base, env.base.highway.vehicle
        ego.position = np.array([base.anchor.position[0] + lead, 4.0 * lane])
        ego.heading = 0.0
        ego.speed = ego.target_speed = speed
        ego.speed_index = ego.speed_to_index(speed)
        ego.on_state_update()
        ego.target_lane_index = ego.lane_index
        base._update_goal()
        base.previous_distance = base.distance_to_goal()
        base.previous_shaping_errors = base.shaping_errors()

    def activate_pass(self, env):
        env.task_index = 2
        env._activate()

    def test_pass_tasks_validate(self):
        self.assertTrue(RelativeTask(1, "pass_left").is_pass)
        self.assertTrue(RelativeTask(1, "pass_right").is_pass)
        with self.assertRaises(ValueError):
            RelativeTask(1, "pass_left", pass_clearance=-1)

    def test_pass_requires_selected_side_and_clearance_without_speed_matching(self):
        for side, lane in (("left", 0), ("right", 2)):
            env = self.make_env(side)
            self.activate_pass(env)
            self.assertEqual(env.base.slot, side)
            for lead, expected in ((-5, False), (0, False), (14.99, False), (15, True), (30, True)):
                self.place(env, lead, lane, speed=22.5)
                self.assertEqual(env.base.in_slot(), expected)
            self.place(env, 20, 2 - lane)
            self.assertFalse(env.base.in_slot())

    def test_early_merge_is_a_route_failure_and_never_advances(self):
        for side in ("left", "right"):
            env = self.make_env(side)
            self.activate_pass(env)
            self.place(env, -10, 1)
            _, reward, done, trunc, info = env.step(1)
            self.assertTrue(done and info["is_route_violation"])
            self.assertFalse(trunc or info["is_success"] or info["is_collision"] or info["task_completed"])
            self.assertEqual(env.task_index, 2)
            self.assertEqual(info["reward_components"]["route_violation"], -50)
            self.assertAlmostEqual(reward, sum(info["reward_components"].values()))

    def test_valid_pass_activates_front_without_resetting(self):
        env = self.make_env()
        self.activate_pass(env)
        road, anchor = env.base.highway.road, env.base.anchor
        self.place(env, 16, 0, speed=20)
        obs, reward, done, trunc, info = env.step(1)
        self.assertFalse(done or trunc or info["is_route_violation"])
        self.assertTrue(info["task_completed"])
        self.assertEqual(info["completed_task"]["slot"], "pass_left")
        self.assertGreaterEqual(info["completed_task"]["ego_lead"], 15)
        self.assertEqual(info["task_kind"], "front")
        self.assertEqual(env.task_index, 3)
        self.assertEqual(obs["task_progress"].argmax(), 3)
        self.assertIs(env.base.highway.road, road)
        self.assertIs(env.base.anchor, anchor)
        self.assertAlmostEqual(reward, sum(info["reward_components"].values()))

    def test_pass_guidance_stays_on_chosen_side(self):
        env = self.make_env("left")
        self.activate_pass(env)
        self.place(env, 5, 2)
        state = env.base.navigation_state()
        self.assertAlmostEqual(state["lateral"], -8)
        self.assertEqual(state["merge_fraction"], 0)
        self.assertEqual(env.base.goal_lane, 0)

    def test_observation_and_reset_contract(self):
        env = self.make_env()
        for side in ("left", "right", "left"):
            obs, info = env.reset(seed=7, options={"passing_side": side})
            self.assertEqual(sum(x.size for x in obs.values()), 76)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(env.tasks[2].slot, "pass_" + side)
            self.assertEqual(info["task_count"], 4)
            self.assertFalse(info["is_route_violation"])
            self.assertEqual(obs["passing_route"].tolist(), [int(side == "left"), int(side == "right")])

    def test_semantic_transfer_preserves_stage_policy(self):
        import torch
        from stable_baselines3 import PPO
        from baseline_dynamic_waypoint.dropout_policy import DropoutMultiInputPolicy
        from task_wrapper.transfer import source_observation, transfer_sequence_weights
        torch.set_num_threads(1)
        source_path = ROOT / "task_wrapper/models/ppo_sequence_overtake_seed7_1m_best.zip"
        source = PPO.load(source_path, device="cpu")
        env = self.make_env()
        params = json.loads(source_path.with_suffix(".json").read_text())["ppo_config"]
        params["policy_kwargs"]["dropout_rate"] = 0.0
        target = PPO(DropoutMultiInputPolicy, env, seed=7, **params)
        transfer_sequence_weights(source, target)
        source.policy.set_training_mode(False)
        target.policy.set_training_mode(False)
        obs, _ = env.reset(seed=7)
        with torch.no_grad():
            for stage in range(5):
                obs["task_progress"] = np.eye(5, dtype=np.float32)[stage]
                a, _ = source.policy.obs_to_tensor(source_observation(obs, source.observation_space))
                b, _ = target.policy.obs_to_tensor(obs)
                torch.testing.assert_close(source.policy.get_distribution(a).distribution.probs,
                                           target.policy.get_distribution(b).distribution.probs)
                torch.testing.assert_close(source.policy.predict_values(a), target.policy.predict_values(b))


if __name__ == "__main__":
    unittest.main()
