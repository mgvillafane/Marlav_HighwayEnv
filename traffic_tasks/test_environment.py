"""python -B -m unittest traffic_tasks.test_environment   (task_wrapper/.venv, from the repository root)"""
import unittest

import numpy as np
from stable_baselines3 import PPO

from traffic_tasks.environment import ONE_CAR, make_env, time_limit


class TrafficTasksTest(unittest.TestCase):
    def setUp(self):
        self.env = make_env()
        self.addCleanup(self.env.close)

    def test_starts_are_varied_and_safe(self):
        cars, lanes, behind = set(), set(), []
        for seed in range(200):
            self.env.reset(seed=seed)
            base, ego = self.env.base, self.env.base.highway.vehicle
            cars.add(len(base.traffic))
            lanes.add(int(ego.lane_index[2]))
            behind.append(np.mean([car.position[0] < ego.position[0] for car in base.traffic]))
            for car in base.traffic:
                if car.lane_index[2] == ego.lane_index[2]:
                    self.assertGreaterEqual(abs(car.position[0] - ego.position[0]) - 5, 8)
        self.assertEqual((cars, lanes), ({3, 4, 5, 6, 7, 8}, {0, 1, 2}))
        self.assertTrue(0.4 < np.mean(behind) < 0.6)

    def test_drawn_goals_are_legal_and_same_seed_repeats(self):
        for seed in range(200):
            first, info = self.env.reset(seed=seed)
            draw, base = info['sampled_tasks'][0], self.env.base
            self.assertTrue(0 <= base.goal_lane <= 2)
            if draw['car_id'] is not None:
                self.assertIs(base.highway.road.vehicles[draw['car_id']], base.anchor)
                self.assertTrue(base.can_host(base.anchor, draw['slot']))
                self.assertEqual(base.goal_place(base.anchor, draw['slot'])[0], base.goal_lane)
                self.assertAlmostEqual(base.goal_place(base.anchor, draw['slot'])[1], base.goal_position[0])
            again, repeated = self.env.reset(seed=seed)
            self.assertEqual(info['sampled_tasks'], repeated['sampled_tasks'])
            for key in first:
                np.testing.assert_array_equal(first[key], again[key])

    def test_target_changes_without_a_reset(self):
        for seed in range(20):
            self.env.reset(seed=seed)
            base, road = self.env.base, self.env.base.highway.road
            for _ in range(5):
                self.env._draw()
                self.assertIs(base.highway.road, road)
                self.assertEqual(base.episode_origin[0], base.highway.vehicle.position[0])
        ids = {draw['car_id'] for draw in self.env.draws if draw['car_id']}
        self.assertGreater(len(ids), 1)

    def test_car_speeds_vary_a_little(self):
        spreads = []
        for seed in range(200):
            self.env.reset(seed=seed)
            speeds = [car.speed for car in self.env.base.traffic]
            self.assertTrue(11 <= min(speeds) and max(speeds) <= 19)
            spreads.append(max(speeds) - min(speeds))
        self.assertLessEqual(max(spreads), 4)
        self.assertGreater(np.mean(spreads), 1.5)

    def test_time_grows_with_the_distance_to_the_goal(self):
        for seed in range(100):
            _, info = self.env.reset(seed=seed)
            distance = self.env.base.distance_to_goal()
            self.assertAlmostEqual(info['task_timeout_seconds'], 15 + 0.2 * distance, delta=0.051)
            self.assertEqual(info['task_timeout_seconds'], time_limit(self.env.base.scenario, distance))
            # Six tasks with the longest limit still fit in the episode.
            self.assertGreaterEqual(self.env.base.env_config['duration'], 6 * self.env.timeout)

    def test_episode_ends_at_the_drawn_limit(self):
        for seed in range(50):
            _, info = self.env.reset(seed=seed)
            done = False
            while not done:
                _, _, terminated, truncated, info = self.env.step(1)
                done = terminated or truncated
            if info['is_task_timeout']:
                self.assertAlmostEqual(info['task_elapsed_seconds'], info['sampled_tasks'][-1]['time_limit'], places=6)
                return
        self.fail('No timeout found.')

    def test_inputs_match_the_one_car_model_and_rewards_add_up(self):
        model = PPO.load(ONE_CAR.with_suffix('.zip'), device='cpu')
        self.assertEqual(model.observation_space, self.env.observation_space)
        obs, _ = self.env.reset(seed=3)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = self.env.step(int(model.predict(obs, deterministic=True)[0]))
            total, done = total + reward, terminated or truncated
        self.assertAlmostEqual(total, sum(info['episode_reward_components'].values()), places=6)


if __name__ == '__main__':
    unittest.main()
