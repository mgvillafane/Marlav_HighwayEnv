"""Contracts for Track B (B1, B2): the reward configurations, the route penalty setting and the launcher."""
from copy import deepcopy
import json
import unittest

import numpy as np

from task_wrapper.experiment import environment_configuration, make_sequence_env
from task_wrapper.task_distribution import sampling_configuration
from track_b.run_arms import command
from track_b.stages import ROOT, STAGES

SHAPING = ("progress", "hold", "lane", "speed_match", "overtake", "timeout", "route_progress", "tracking")


CONFIGS = {"his": "track_b/configs/his.json", "ours": "track_b/configs/ours.json",
           "success_only": "track_b/configs/success_only.json"}


def configuration(arm):
    meta = json.loads((ROOT / CONFIGS[arm]).read_text(encoding="utf-8-sig"))
    config = environment_configuration(meta)
    config["goal_config"]["task_distribution"] = json.loads(
        (ROOT / STAGES["b1"]["task_distribution"]).read_text(encoding="utf-8-sig"))
    return sampling_configuration(config), meta


class RewardConfigurationTests(unittest.TestCase):
    def test_arms_differ_only_in_reward_weights(self):
        his = json.loads((ROOT / "track_b/configs/his.json").read_text(encoding="utf-8-sig"))
        ours = json.loads((ROOT / "track_b/configs/ours.json").read_text(encoding="utf-8-sig"))
        ours.pop("track_b_note")
        for meta in (his, ours):
            meta["environment"].pop("reward_weights")
        self.assertEqual(his, ours)

    def test_success_only_differs_from_ours_only_in_reward_weights(self):
        ours = json.loads((ROOT / CONFIGS["ours"]).read_text(encoding="utf-8-sig"))
        success = json.loads((ROOT / CONFIGS["success_only"]).read_text(encoding="utf-8-sig"))
        for meta in (ours, success):
            meta.pop("track_b_note")
            meta["environment"].pop("reward_weights")
        self.assertEqual(ours, success)

    def test_success_only_pays_only_for_completed_tasks(self):
        config, meta = configuration("success_only")
        weights = meta["environment"]["reward_weights"]
        self.assertEqual(weights["goal"], 1.0)
        self.assertTrue(all(value == 0 for key, value in weights.items() if key != "goal"))
        self.assertEqual(config["goal_config"]["pass_task"]["route_penalty"], 0.0)
        env = make_sequence_env(deepcopy(config))
        rng = np.random.default_rng(1)
        ends = set()
        try:
            for seed in range(10_000, 10_010):
                env.reset(seed=seed)
                done = False
                while not done:
                    _, reward, terminated, truncated, info = env.step(int(rng.integers(5)))
                    for key, value in info["reward_components"].items():
                        self.assertIn(value, (0.0, 1.0) if key == "goal" else (0.0,), key)
                    self.assertAlmostEqual(reward, info["reward_components"]["goal"], places=9)
                    done = terminated or truncated
                ends.add(info.get("termination_reason"))
        finally:
            env.close()
        self.assertTrue(ends, "episodes must still end (crash, timeout or route violation)")

    def test_his_config_is_marcos_source_unchanged(self):
        source = (ROOT / "task_wrapper/models/ppo_pass_simple_continue_seed7_2m.json").read_bytes()
        self.assertEqual((ROOT / "track_b/configs/his.json").read_bytes(), source)

    def test_route_penalty_defaults_to_fifty_and_follows_reward_weights(self):
        his, _ = configuration("his")
        ours, _ = configuration("ours")
        self.assertEqual(his["goal_config"]["pass_task"]["route_penalty"], 50.0)
        self.assertEqual(ours["goal_config"]["pass_task"]["route_penalty"], 1.0)
        broken = deepcopy(ours)
        broken["reward_weights"]["route_violation"] = -1.0
        with self.assertRaises(ValueError):
            sampling_configuration(broken)

    def test_ours_pays_only_goal_crash_time_and_route_terms(self):
        config, meta = configuration("ours")
        weights = meta["environment"]["reward_weights"]
        self.assertEqual((weights["goal"], weights["collision"], weights["time"], weights["route_violation"]),
                         (1.0, 1.0, 0.004, 1.0))
        self.assertTrue(all(weights[key] == 0 for key in SHAPING))
        env = make_sequence_env(deepcopy(config))
        self.assertEqual(env.base.route_penalty, 1.0)
        rng = np.random.default_rng(0)
        allowed = {"goal": {0.0, 1.0}, "collision": {0.0, -1.0}, "time": {-0.004},
                   "route_violation": {0.0, -1.0}}
        seen = set()
        try:
            for seed in range(10_000, 10_010):
                env.reset(seed=seed)
                done = False
                while not done:
                    _, reward, terminated, truncated, info = env.step(int(rng.integers(5)))
                    parts = info["reward_components"]
                    for key, value in parts.items():
                        if key in allowed:
                            self.assertTrue(any(np.isclose(value, a) for a in allowed[key]), (key, value))
                        else:
                            self.assertEqual(value, 0.0, key)
                    self.assertAlmostEqual(reward, sum(parts.values()), places=9)
                    seen.update(key for key, value in parts.items() if value)
                    done = terminated or truncated
        finally:
            env.close()
        self.assertIn("time", seen)

    def test_his_rewards_are_unchanged(self):
        config, _ = configuration("his")
        env = make_sequence_env(deepcopy(config))
        try:
            self.assertEqual(env.base.route_penalty, 50.0)
            env.reset(seed=10_000)
            _, _, _, _, info = env.step(1)
            self.assertAlmostEqual(info["reward_components"]["time"], -0.05)
        finally:
            env.close()


class LauncherTests(unittest.TestCase):
    def test_command_records_one_iv_and_its_control(self):
        args = command("b1", "ours", 107, "trackb_b1_ours_seed107")
        joined = " ".join(args)
        for part in ("--from-scratch", "--config-from track_b/configs/ours.json", "--seed 107",
                     "--task-distribution task_wrapper/mixed_tasks.json", "--timesteps 4000000",
                     "--hyperparameters conservative", "--rollout-steps 1000", "--num-envs 4",
                     "--iv environment.reward_weights", "--iv-value ours",
                     "--control-run trackb_b1_his_seed107"):
            self.assertIn(part, joined)
        self.assertNotIn("--control-run", " ".join(command("b1", "his", 107, "trackb_b1_his_seed107")))
        self.assertNotIn("--learning-rate", joined)

    def test_b2_round_one_is_success_only_from_scratch(self):
        joined = " ".join(command("b2", "r1", 207, "trackb_b2_r1_seed207"))
        for part in ("--from-scratch", "--config-from track_b/configs/success_only.json", "--seed 207",
                     "--timesteps 2000000", "--hyperparameters conservative", "--learning-rate 3e-05",
                     "--final-learning-rate 2e-05", "--iv training_order"):
            self.assertIn(part, joined)
        self.assertNotIn("--init-model", joined)
        self.assertNotIn("--control-run", joined)

    def test_b2_round_two_starts_from_round_one_with_our_reward(self):
        joined = " ".join(command("b2", "r2", 207, "trackb_b2_r2_seed207"))
        for part in ("--init-model task_wrapper/models/trackb_b2_r1_seed207.zip",
                     "--config-from track_b/configs/ours.json", "--seed 207", "--timesteps 2000000",
                     "--learning-rate 2e-05", "--final-learning-rate 1e-05", "--iv training_order",
                     "--control-run trackb_b1_ours_seed207"):
            self.assertIn(part, joined)
        self.assertNotIn("--from-scratch", joined)

    def test_b2_learning_rate_matches_b1_at_every_step(self):
        from task_wrapper.train import linear_learning_rate
        b1_total, b2_round = STAGES["b1"]["timesteps"], STAGES["b2"]["timesteps"]
        b1 = linear_learning_rate(3e-5, 1e-5)
        rounds = [linear_learning_rate(*STAGES["b2"]["rounds"][arm]["learning_rate"]) for arm in ("r1", "r2")]
        self.assertEqual(2 * b2_round, b1_total)
        for step in range(0, b1_total + 1, 250_000):
            index = min(step // b2_round, 1)
            within = step - index * b2_round
            self.assertAlmostEqual(rounds[index](1 - within / b2_round), b1(1 - step / b1_total), places=12)


if __name__ == "__main__":
    unittest.main()
