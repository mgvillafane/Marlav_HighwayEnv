"""Check balanced scenario generation and the optimized observation path before long training."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from task_wrapper.demo import DEFAULT_MODEL
from task_wrapper.experiment import OvertakeSequenceEnv, environment_configuration


class SequenceTrainingTests(unittest.TestCase):
    def configuration(self):
        return environment_configuration(json.loads(DEFAULT_MODEL.with_suffix(".json").read_text()))

    def test_scratch_initialization_never_loads_weights_and_can_train(self):
        import torch
        from stable_baselines3 import PPO
        from task_wrapper.experiment import make_sequence_env
        from task_wrapper.train import initialize_policy

        torch.set_num_threads(1)
        configuration = self.configuration()
        configuration["goal_config"]["pass_task"] = {"clearance": 15.0, "route_penalty": 50.0, "conditioning": "side"}
        env = make_sequence_env(configuration)
        self.addCleanup(env.close)
        params = {"learning_rate": 3e-5, "n_steps": 16, "batch_size": 16, "n_epochs": 1,
                  "device": "cpu", "policy_kwargs": {"net_arch": {"pi": [32], "vf": [32]}, "dropout_rate": 0.0}}
        with patch.object(PPO, "load", side_effect=AssertionError("Scratch training must not load a checkpoint")):
            model, initialization = initialize_policy(env, params, configuration, seed=7)
            self.assertEqual(initialization["kind"], "random_from_scratch")
            self.assertEqual(initialization["lifetime_timesteps"], 0)
            self.assertFalse(initialization["pretrained_weights_loaded"])
            self.assertIsNone(initialization["model"])
            self.assertEqual(model.num_timesteps, 0)
            self.assertEqual(model.policy.features_extractor.features_dim, 76)
            before = {name: tensor.clone() for name, tensor in model.policy.state_dict().items()}
            model.learn(total_timesteps=32)
        self.assertEqual(model.num_timesteps, 32)
        self.assertTrue(any(not torch.equal(before[name], tensor) for name, tensor in model.policy.state_dict().items()))

    def test_both_plans_are_legal_and_seed_reproducible(self):
        env = OvertakeSequenceEnv(self.configuration())
        self.addCleanup(env.close)
        sampled = set()
        for seed in range(20):
            a, initial = env.reset(seed=seed)
            side = env.tasks[1].slot
            sampled.add(side)
            self.assertEqual(initial["planned_side"], side)
            self.assertEqual(env.tasks[0].slot, "back")
            lane = env.base.anchor.lane_index[2]
            self.assertTrue(lane > 0 if side == "left" else lane < 2)
            self.assertEqual(sum(x.size for x in a.values()), 73)
            self.assertTrue(env.observation_space.contains(a))
            b, again = env.reset(seed=seed)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
            self.assertEqual(initial["vehicle_registry"], again["vehicle_registry"])
        self.assertEqual(sampled, {"left", "right"})

    def test_forced_evaluation_sides_are_legal_without_seed_filtering(self):
        env = OvertakeSequenceEnv(self.configuration())
        self.addCleanup(env.close)
        for seed in range(10000, 10010):
            for side in ("left", "right"):
                _, info = env.reset(seed=seed, options={"passing_side": side})
                self.assertEqual(env.tasks[1].slot, side)
                self.assertEqual(info["planned_side"], side)
                self.assertEqual(env.base.slot, "back")

    def test_fast_observation_does_not_change_observations_or_transitions(self):
        fast = OvertakeSequenceEnv(self.configuration(), fast_observation=True)
        native = OvertakeSequenceEnv(self.configuration(), fast_observation=False)
        self.addCleanup(fast.close)
        self.addCleanup(native.close)
        for seed in range(5):
            a, _ = fast.reset(seed=seed)
            b, _ = native.reset(seed=seed)
            for action in [1, 0, 1, 3, 1, 4] * 4:
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
                a, reward, done, trunc, info = fast.step(action)
                b, other_reward, other_done, other_trunc, other_info = native.step(action)
                self.assertEqual((reward, done, trunc), (other_reward, other_done, other_trunc))
                self.assertEqual(info["task_index"], other_info["task_index"])
                if done or trunc:
                    break


if __name__ == "__main__":
    unittest.main()
