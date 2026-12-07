"""Run with: python -B -m unittest crosscheck.test_crosscheck (about 4 minutes)."""
from types import SimpleNamespace
import unittest

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from baseline_dynamic_waypoint.config import SLOTS
from baseline_dynamic_waypoint.dropout_policy import DropoutMultiInputPolicy
from baseline_dynamic_waypoint.maneuver_guidance import ManeuverGuidanceEnv
from crosscheck.compare import wilson
from crosscheck.environment import CrosscheckEnv
from crosscheck.episodes import TEST_SET
from crosscheck.metadrive_observation import FEATURES
from crosscheck.rllib_ppo import RLlibStylePPO, next_kl_coeff
from crosscheck.setups import BASE_METADATA, HENRY_REWARD, SETUPS, environment_for, ppo_for
from crosscheck.train import make_env


class EnvironmentTests(unittest.TestCase):
    def make(self, name):
        env = CrosscheckEnv(**environment_for(name))
        self.addCleanup(env.close)
        return env

    def place(self, env, along=0.0, across=0.0, speed_error=0.0):
        """Put ego at an offset from its slot, aligned with the lane."""
        lane = env.highway.road.network.get_lane(env.slot_lane_index)
        ego = env.highway.vehicle
        ego.position = lane.position(lane.local_coordinates(env.goal_position)[0] + along, across).astype(float)
        ego.heading, ego.speed = 0.0, env.anchor.speed + speed_error
        ego.target_speed, ego.target_lane_index = ego.speed, env.slot_lane_index
        ego.on_state_update()

    def test_every_setup_changes_only_what_it_names(self):
        """Same seed and actions: base is the original task, and all seven share its dynamics and outcomes."""
        reference = ManeuverGuidanceEnv(**BASE_METADATA["environment"])
        self.addCleanup(reference.close)
        envs = {name: self.make(name) for name in SETUPS}
        rng = np.random.default_rng(0)
        for seed in range(12):
            expected, _ = reference.reset(seed=seed)
            observations = {name: env.reset(seed=seed)[0] for name, env in envs.items()}
            done = False
            while not done:
                for name, observation in observations.items():
                    if name == "nativeobs":
                        continue
                    for key, value in expected.items():
                        wanted = np.zeros_like(value) if (name, key) == ("nonav", "navigation") else value
                        np.testing.assert_array_equal(observation[key], wanted, f"{name} {key}")
                action = int(rng.integers(5))
                expected, reward, terminated, truncated, info = reference.step(action)
                done = terminated or truncated
                for name, env in envs.items():
                    observations[name], got, *ended, got_info = env.step(action)
                    self.assertEqual(ended, [terminated, truncated], name)
                    np.testing.assert_array_equal(got_info["ego_position"], info["ego_position"])
                    if name in ("base", "mdppo", "nonav", "nativeobs"):
                        self.assertEqual(got, reward, name)
                    elif name == "henry_scratch":
                        self.assertAlmostEqual(got, info["is_success"] - info["is_collision"] - 0.004)
                    elif name == "henry_success_first":
                        self.assertEqual(got, float(info["is_success"]))

    def test_reward_switch(self):
        env = self.make("henry_success_first")
        env.reset(seed=1)
        self.assertEqual(env.step(1)[1], 0.0)
        env.set_reward_weights(SETUPS["henry_success_first"]["second_half_weights"])
        self.assertEqual(env.reward_weights, HENRY_REWARD)
        self.assertAlmostEqual(env.step(1)[1], -0.004)

    def test_metadrive_reward_pays_own_motion_toward_the_goal(self):
        env = self.make("mdreward")
        env.reset(seed=3, options={"slot": "back"})
        self.place(env, along=-40.0)
        before = env.highway.vehicle.position.copy()
        reward, info = env.step(1)[1], env.last_components
        moved = env.highway.vehicle.position[0] - before[0]
        self.assertAlmostEqual(reward, moved, places=6)  # Straight at the goal: 1 per metre driven.
        self.assertEqual(info["md_near_bonus"], 0.0)
        # Sideways metres count three times; a step is clipped at 2 m.
        self.place(env, across=1.0)
        ego, lane = env.highway.vehicle, env.highway.road.network.get_lane(env.slot_lane_index)
        s = lane.local_coordinates(env.goal_position)[0]
        self.assertAlmostEqual(env.metadrive_reward(lane.position(s, 1.5), False, False)["md_progress"], 1.5)
        self.assertEqual(env.metadrive_reward(lane.position(s, 3.5), False, False)["md_progress"], 2.0)
        self.assertEqual(env.metadrive_reward(ego.position, False, True)["md_crash"], -5.0)

    def test_metadrive_near_bonus_and_success(self):
        env = self.make("mdreward")
        env.reset(seed=3, options={"slot": "back"})
        bonus = lambda: env.metadrive_reward(env.highway.vehicle.position, False, False)["md_near_bonus"]
        for placed, expected in (({}, 0.3), ({"speed_error": 4.0}, 0.2), ({"across": 2.5, "speed_error": 4.0}, 0.1),
                                 ({"along": 5.5}, 0.0), ({"across": 4.5}, 0.0)):
            self.place(env, **placed)
            self.assertAlmostEqual(bonus(), expected, msg=str(placed))
        env.reset(seed=3, options={"slot": "back"})
        terminated = False
        while not terminated:
            self.place(env)
            _, _, terminated, _, info = env.step(1)
        self.assertTrue(info["is_success"])
        expected = 10 + (300 - 5) * (env.anchor.speed * 0.1 + 0.3)  # The slot is held for 5 decisions.
        self.assertAlmostEqual(info["reward_components"]["md_success"], expected)

    def test_native_observation(self):
        env = self.make("nativeobs")
        self.assertEqual(len(FEATURES), 161)
        self.assertEqual(len(set(FEATURES)), 161)
        rng = np.random.default_rng(1)
        for index, slot in enumerate(SLOTS):
            observation, _ = env.reset(seed=index, options={"slot": slot})
            for _ in range(60):
                self.assertTrue(env.observation_space.contains(observation))
                values = dict(zip(FEATURES, observation["state"].astype(float)))
                ego, car = env.highway.vehicle, env.anchor
                along, across = env.slot_error()
                expected = {f"goal_is_{slot}": 1.0, "goal_dlong": -along / 50, "goal_dlat": -across / 12,
                            "fine_dlong": -along / 5, "fine_dv": (ego.speed - car.speed) / 5,
                            "fine_hold_ok": float(env.in_slot()), "target_speed": car.speed / 30,
                            "car0.distance": np.linalg.norm(car.position - ego.position) / 150, "car1.present": 0.0,
                            "ego.speed": ego.speed / 30, "ego.route_completion": (ego.position[0] - env.episode_origin[0]) / 1000,
                            "state.left_edge": np.clip((ego.position[1] + 2) / 16, 0, 1)}
                if abs(ego.heading) < 1e-9:  # Left is positive: a car in a lower lane is on the left.
                    expected["target_y"] = (ego.position[1] - car.position[1]) / 50
                for name, value in expected.items():
                    self.assertAlmostEqual(values[name], float(np.clip(value, -1, 1)), places=5, msg=name)
                observation, _, terminated, truncated, _ = env.step(int(rng.integers(5)))
                if terminated or truncated:
                    break

    def test_test_set_is_balanced_and_repeatable(self):
        self.assertEqual([sum(row["slot"] == slot for row in TEST_SET) for slot in SLOTS], [25] * 4)
        self.assertEqual(len({row["seed"] for row in TEST_SET}), 100)
        first, second = self.make("base"), self.make("nativeobs")
        for row in TEST_SET[:20]:
            scenarios = [env.reset(seed=row["seed"], options={"slot": row["slot"]})[1]["initial_scenario"]
                         for env in (first, second)]
            self.assertEqual(*scenarios)
            self.assertEqual(scenarios[0]["slot"], row["slot"])


class PPOTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(ppo_for("mdreward"), (BASE_METADATA["ppo_config"], 4))
        settings, workers = ppo_for("mdppo")
        self.assertEqual(workers * settings["n_steps"], 20_000)
        self.assertEqual(settings["policy_kwargs"], BASE_METADATA["ppo_config"]["policy_kwargs"])

    def test_kl_coefficient(self):
        self.assertEqual([next_kl_coeff(0.2, kl, 0.01) for kl in (0.021, 0.015, 0.004)], [0.2 * 1.5, 0.2, 0.1])

    def test_loss_and_update(self):
        env = DummyVecEnv([lambda: make_env(environment_for("mdppo"))])
        settings, _ = ppo_for("mdppo")
        settings.update(n_steps=100, batch_size=32, n_epochs=2)
        model = RLlibStylePPO(DropoutMultiInputPolicy, env, seed=0, **settings)
        self.addCleanup(env.close)
        logits = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
        old = torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        actions, advantages = torch.tensor([[0.0], [1.0]]), torch.tensor([1.0, -1.0])
        returns, values = torch.tensor([2.0, 50.0]), torch.tensor([[1.0], [0.0]])
        old_log_prob = torch.log_softmax(old, 1).gather(1, actions.long()).flatten()
        policy = model.policy
        model.policy = SimpleNamespace(
            get_distribution=lambda _: SimpleNamespace(distribution=torch.distributions.Categorical(logits=logits)),
            predict_values=lambda _: values)
        loss, record = model.minibatch_loss(SimpleNamespace(
            observations=None, actions=actions, advantages=advantages, returns=returns, old_log_prob=old_log_prob), old)
        model.policy = policy
        new_p, old_p = torch.softmax(logits, 1), torch.softmax(old, 1)
        ratio = (new_p / old_p).gather(1, actions.long()).flatten()
        normal = advantages / advantages.std()
        surrogate = torch.min(normal * ratio, normal * ratio.clamp(0.7, 1.3)).mean()
        kl = (old_p * (old_p / new_p).log()).sum(1).mean()
        self.assertAlmostEqual(record["value_loss"], (1.0 + 10.0) / 2)  # 50^2 is clipped at 10.
        self.assertAlmostEqual(loss.item(), (-surrogate + 5.5 + 0.2 * kl).item(), places=5)
        before = [parameter.clone() for parameter in policy.parameters()]
        model.learn(200)
        self.assertEqual(model._n_updates, 4)  # Two rollouts, two passes each.
        self.assertTrue(any((a != b).any() for a, b in zip(before, policy.parameters())))
        self.assertNotEqual(model.kl_coeff, 0.2)  # A 100-decision update barely moves the policy.

    def test_interval(self):
        self.assertEqual([round(value) for value in wilson(91, 100)], [84, 95])  # As in hanjook's document.
        self.assertEqual([round(value) for value in wilson(100, 100)], [96, 100])


if __name__ == "__main__":
    unittest.main()
