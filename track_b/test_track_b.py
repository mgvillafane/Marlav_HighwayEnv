"""Contracts for Track B (B1-B4): reward configurations, route penalty, practice starts, the launcher and checks."""
from copy import deepcopy
import json
import unittest

import numpy as np

from task_wrapper.experiment import environment_configuration, make_sequence_env
from task_wrapper.task_distribution import TASKS, sampling_configuration, validate_distribution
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


    def test_b3_round_one_adds_only_practice_starts(self):
        joined = " ".join(command("b3", "r1", 7, "trackb_b3_r1_seed7"))
        for part in ("--from-scratch", "--config-from track_b/configs/success_only.json", "--seed 7",
                     "--task-distribution track_b/configs/mixed_tasks_practice.json", "--timesteps 2000000",
                     "--learning-rate 3e-05", "--final-learning-rate 2e-05", "--iv round_1_start_states",
                     "--control-run trackb_b2_r1_seed7"):
            self.assertIn(part, joined)
        b2 = command("b2", "r1", 7, "trackb_b2_r1_seed7")
        b3 = command("b3", "r1", 7, "trackb_b3_r1_seed7")
        differing = {a for a, b in zip(b2, b3) if a != b}
        self.assertEqual(len(b2) + 2, len(b3))  # B3 names its control run; B2's round 1 had none.
        self.assertTrue(differing <= {"trackb_b2_r1_seed7", "task_wrapper/mixed_tasks.json", "training_order",
                                      "success_first: round 1 of 2 (success only)"}, differing)

    def test_b3_round_two_is_b2_round_two_from_b3_round_one(self):
        joined = " ".join(command("b3", "r2", 7, "trackb_b3_r2_seed7"))
        for part in ("--init-model task_wrapper/models/trackb_b3_r1_seed7.zip", "--config-from track_b/configs/ours.json",
                     "--task-distribution task_wrapper/mixed_tasks.json", "--learning-rate 2e-05",
                     "--final-learning-rate 1e-05", "--control-run trackb_b2_r2_seed7"):
            self.assertIn(part, joined)

    def test_b4_round_one_changes_only_the_practice_task_file(self):
        b3 = command("b3", "r1", 7, "trackb_b3_r1_seed7")
        b4 = command("b4", "r1", 7, "trackb_b4_r1_seed7")
        self.assertEqual(len(b3), len(b4))
        differing = {(a, b) for a, b in zip(b3, b4) if a != b}
        self.assertEqual(differing, {
            ("trackb_b3_r1_seed7", "trackb_b4_r1_seed7"),
            ("track_b/configs/mixed_tasks_practice.json", "track_b/configs/mixed_tasks_task_end.json"),
            ("round_1_start_states", "practice_start_placement"),
            ("practice_starts: round 1 of 2 (success only, 50% practice starts)",
             "practice_start_placement: task_end, round 1 of 2 (success only, 50% practice starts)"),
            ("trackb_b2_r1_seed7", "trackb_b3_r1_seed7")})

    def test_b4_round_two_is_b3_round_two_from_b4_round_one(self):
        b3 = command("b3", "r2", 107, "trackb_b3_r2_seed107")
        b4 = command("b4", "r2", 107, "trackb_b4_r2_seed107")
        differing = {(a, b) for a, b in zip(b3, b4) if a != b}
        self.assertEqual(differing, {
            ("trackb_b3_r2_seed107", "trackb_b4_r2_seed107"),
            ("task_wrapper/models/trackb_b3_r1_seed107.zip", "task_wrapper/models/trackb_b4_r1_seed107.zip"),
            ("round_1_start_states", "practice_start_placement"),
            ("practice_starts: round 2 of 2 (c1w0t4, natural starts)",
             "practice_start_placement: task_end, round 2 of 2 (c1w0t4, natural starts)"),
            ("trackb_b2_r2_seed107", "trackb_b3_r2_seed107")})


def practice_configuration(probability=1.0, task_file="mixed_tasks_practice.json"):
    config, _ = configuration("ours")
    settings = json.loads((ROOT / "track_b/configs" / task_file).read_text(encoding="utf-8-sig"))
    settings["practice_starts"]["probability"] = probability
    config["goal_config"]["task_distribution"] = settings
    return sampling_configuration(config)


class PracticeStartTests(unittest.TestCase):
    def test_task_files_differ_only_in_practice_starts(self):
        natural = json.loads((ROOT / "task_wrapper/mixed_tasks.json").read_text(encoding="utf-8-sig"))
        practice = json.loads((ROOT / "track_b/configs/mixed_tasks_practice.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(practice.pop("practice_starts"),
                         {"probability": 0.5, "offset_range": [-40.0, 40.0], "min_same_lane_gap": 10.0,
                          "speed": "match_car"})
        practice.pop("track_b_note")
        self.assertEqual(practice, natural)

    def test_without_practice_episodes_are_unchanged(self):
        natural, _ = configuration("ours")
        for config in (natural, practice_configuration(0.0)):
            env = make_sequence_env(deepcopy(config))
            rng, trace = np.random.default_rng(3), []
            try:
                for seed in (10_000, 10_001, 10_002):
                    obs, info = env.reset(seed=seed)
                    trace.append(np.concatenate([np.ravel(v) for v in obs.values()]))
                    for _ in range(60):
                        obs, reward, terminated, truncated, info = env.step(int(rng.integers(5)))
                        trace.append(np.concatenate([np.ravel(v) for v in obs.values()] + [[reward]]))
                        if terminated or truncated:
                            break
            finally:
                env.close()
            if config is natural:
                reference = trace
            else:
                self.assertEqual(len(trace), len(reference))
                for a, b in zip(trace, reference):
                    np.testing.assert_array_equal(a, b)

    def test_practice_start_places_ego_next_to_its_car(self):
        env = make_sequence_env(deepcopy(practice_configuration(1.0)))
        offsets, lanes = [], set()
        try:
            for seed in range(20_000, 20_150):
                _, info = env.reset(seed=seed)
                start = info["practice_start"]
                ego, car = env.base.highway.vehicle, env.base.anchor
                lane = env.base.highway.road.network.get_lane(car.lane_index)
                offset = lane.local_coordinates(ego.position)[0] - lane.local_coordinates(car.position)[0]
                self.assertAlmostEqual(offset, start["offset"], places=6)
                self.assertTrue(-40 <= offset <= 40)
                self.assertEqual(int(ego.lane_index[2]), start["lane"])
                if ego.lane_index == car.lane_index:
                    self.assertGreaterEqual(abs(offset), 10)
                self.assertAlmostEqual(ego.speed, car.speed)
                self.assertTrue(ego.on_road)
                self.assertEqual(env.base.episode_origin[0], ego.position[0])
                offsets.append(offset)
                lanes.add(start["lane"])
                for _ in range(10):  # Holding lane and speed never crashes from a practice start.
                    _, _, terminated, _, info = env.step(1)
                    self.assertFalse(info["is_collision"])
                    if terminated:
                        break
        finally:
            env.close()
        self.assertEqual(lanes, {0, 1, 2})
        self.assertLess(min(offsets), -30)
        self.assertGreater(max(offsets), 30)

    def test_practice_starts_keep_the_natural_task_draws(self):
        tasks = {}
        for probability in (0.0, 1.0):
            env = make_sequence_env(deepcopy(practice_configuration(probability)))
            try:
                tasks[probability] = [env.reset(seed=seed)[1]["sampled_tasks"][0]["slot"] for seed in range(20_000, 20_040)]
            finally:
                env.close()
        self.assertEqual(tasks[0.0], tasks[1.0])

    def test_half_of_the_episodes_start_as_practice(self):
        env = make_sequence_env(deepcopy(practice_configuration(0.5)))
        try:
            env.reset(seed=30)
            started = [env.reset()[1]["practice_start"] is not None for _ in range(400)]
        finally:
            env.close()
        self.assertTrue(0.42 < np.mean(started) < 0.58, np.mean(started))

    def test_evaluation_uses_the_natural_start(self):
        import csv
        import tempfile
        from task_wrapper.evaluate import evaluate

        class Idle:
            def predict(self, observation, deterministic=True):
                return np.array(1), None

        config = practice_configuration(1.0)
        with tempfile.TemporaryDirectory() as directory:
            evaluate(Idle(), config, directory, episodes=3, seed=20_000, prefix="practice_check")
            with open(f"{directory}/practice_check_episodes.csv", newline="") as handle:
                gaps = {float(row["anchor_gap"]) for row in csv.DictReader(handle)}
        self.assertEqual(gaps, {35.0})
        self.assertIn("practice_starts", config["goal_config"]["task_distribution"])  # The caller's copy is untouched.

    def test_invalid_practice_settings_are_rejected(self):
        settings = json.loads((ROOT / "track_b/configs/mixed_tasks_practice.json").read_text(encoding="utf-8-sig"))
        validate_distribution(settings)
        for key, value in (("probability", 1.5), ("offset_range", [10.0, -10.0]), ("offset_range", [-80.0, 40.0]),
                           ("min_same_lane_gap", 4.0), ("speed", 20.0)):
            broken = deepcopy(settings)
            broken["practice_starts"][key] = value
            with self.assertRaises(ValueError, msg=key):
                validate_distribution(broken)
        broken = deepcopy(settings)
        broken["practice_starts"]["extra"] = 1
        with self.assertRaises(ValueError):
            validate_distribution(broken)


class TaskEndStartTests(unittest.TestCase):
    """B4: practice starts where a dynamic task ends, instead of B3's uniform placement."""

    def test_task_files_differ_only_in_practice_starts(self):
        uniform = json.loads((ROOT / "track_b/configs/mixed_tasks_practice.json").read_text(encoding="utf-8-sig"))
        task_end = json.loads((ROOT / "track_b/configs/mixed_tasks_task_end.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(task_end.pop("practice_starts"),
                         {"probability": 0.5, "placement": "task_end", "jitter": 5.0, "speed": "match_car"})
        for settings in (uniform, task_end):
            settings.pop("practice_starts", None)
            settings.pop("track_b_note")
        self.assertEqual(task_end, uniform)
        validate_distribution(json.loads((ROOT / "track_b/configs/mixed_tasks_task_end.json").read_text()))

    def test_task_end_poses_match_the_success_regions(self):
        from task_wrapper.task_distribution import task_end_pose
        goal = practice_configuration(1.0, "mixed_tasks_task_end.json")["goal_config"]
        self.assertEqual({task: task_end_pose(task, goal) for task in TASKS},
                         {"front": (0, 20.0), "back": (0, -15.0), "left": (-1, 0.0), "right": (1, 0.0),
                          "pass_left": (-1, 20.0), "pass_right": (1, 20.0)})

    def test_task_end_start_places_ego_where_a_task_ends(self):
        from task_wrapper.task_distribution import task_end_pose
        config = practice_configuration(1.0, "mixed_tasks_task_end.json")
        env = make_sequence_env(deepcopy(config))
        ends, beside = [], 0
        try:
            for seed in range(20_000, 20_180):
                _, info = env.reset(seed=seed)
                start = info["practice_start"]
                ego, car = env.base.highway.vehicle, env.base.anchor
                lane = env.base.highway.road.network.get_lane(car.lane_index)
                offset = lane.local_coordinates(ego.position)[0] - lane.local_coordinates(car.position)[0]
                step, nominal = task_end_pose(start["task_end"], config["goal_config"])
                self.assertAlmostEqual(offset, start["offset"], places=6)
                self.assertLessEqual(abs(offset - nominal), 5.0 + 1e-9)
                self.assertEqual(int(ego.lane_index[2]), int(car.lane_index[2]) + step)
                self.assertEqual(int(ego.lane_index[2]), start["lane"])
                if ego.lane_index == car.lane_index:
                    self.assertGreaterEqual(abs(offset), 10)
                self.assertAlmostEqual(ego.speed, car.speed)
                self.assertTrue(ego.on_road)
                ends.append(start["task_end"])
                beside += int(step != 0 and abs(offset) <= 5)
                for _ in range(10):  # Holding lane and speed never crashes from a task-end start.
                    _, _, terminated, _, info = env.step(1)
                    self.assertFalse(info["is_collision"])
                    if terminated:
                        break
        finally:
            env.close()
        self.assertEqual(set(ends), set(TASKS))
        self.assertTrue(0.25 < beside / len(ends) < 0.42, beside / len(ends))  # LEFT and RIGHT ends: a third.

    def test_task_end_starts_keep_b3s_practice_episodes_and_the_task_draws(self):
        chosen, tasks = {}, {}
        for task_file in ("mixed_tasks_practice.json", "mixed_tasks_task_end.json"):
            env = make_sequence_env(deepcopy(practice_configuration(0.5, task_file)))
            try:
                infos = [env.reset(seed=seed)[1] for seed in range(20_000, 20_060)]
            finally:
                env.close()
            chosen[task_file] = [info["practice_start"] is not None for info in infos]
            tasks[task_file] = [info["sampled_tasks"][0]["slot"] for info in infos]
        self.assertEqual(chosen["mixed_tasks_practice.json"], chosen["mixed_tasks_task_end.json"])
        self.assertEqual(tasks["mixed_tasks_practice.json"], tasks["mixed_tasks_task_end.json"])
        self.assertTrue(any(chosen["mixed_tasks_task_end.json"]) and not all(chosen["mixed_tasks_task_end.json"]))

    def test_invalid_task_end_settings_are_rejected(self):
        settings = json.loads((ROOT / "track_b/configs/mixed_tasks_task_end.json").read_text(encoding="utf-8-sig"))
        for key, value in (("jitter", 6.0), ("jitter", -1.0), ("placement", "uniform"), ("probability", -0.1),
                           ("speed", 20.0)):
            broken = deepcopy(settings)
            broken["practice_starts"][key] = value
            with self.assertRaises(ValueError, msg=(key, value)):
                validate_distribution(broken)
        broken = deepcopy(settings)
        broken["practice_starts"]["offset_range"] = [-40.0, 40.0]
        with self.assertRaises(ValueError):
            validate_distribution(broken)



class PracticeShareTests(unittest.TestCase):
    """checks/practice_share.py: attempt counting and the exact share of six-task lists."""

    def test_attempts_per_training_episode(self):
        from track_b.checks.practice_share import attempts
        self.assertEqual(attempts({"success": "1", "completed_tasks": "6"}), 6)
        self.assertEqual(attempts({"success": "0", "completed_tasks": "0"}), 1)
        self.assertEqual(attempts({"success": "0", "completed_tasks": "4"}), 5)

    def test_exact_list_shares_match_the_task_draws(self):
        # The draw rule of task_wrapper/mixed_goals.py (_draw), with the generator reset() seeds per episode.
        from track_b.checks.practice_share import TASK_KINDS, crossing_share, list_shares
        self.assertEqual(TASK_KINDS, TASKS)
        for p in (0.2, 0.0):
            exact = list_shares(p)
            lists = []
            for seed in range(5_000_000, 5_020_000):
                rng = np.random.default_rng(np.random.SeedSequence([seed, 917]))
                lists.append(["static" if p and rng.random() < p else TASKS[int(rng.integers(len(TASKS)))]
                              for _ in range(6)])
            cross = np.mean([any({t[i - 1], t[i]} == {"left", "right"} for i in range(1, 6)) for t in lists])
            back = np.mean([any(t[i] == "back" and t[i - 1] in ("left", "right") for i in range(1, 6)) for t in lists])
            self.assertAlmostEqual(exact["crossing"], cross, delta=0.01)
            self.assertAlmostEqual(exact["back_after_side"], back, delta=0.01)
            pairs = np.mean([{t[i - 1], t[i]} == {"left", "right"} for t in lists for i in range(1, 6)])
            self.assertAlmostEqual(crossing_share(p), pairs, delta=0.005)


if __name__ == "__main__":
    unittest.main()
