"""python -B -m unittest traffic_tasks.test_environment   (task_wrapper/.venv, from the repository root)"""
import unittest

import numpy as np
from stable_baselines3 import PPO

from task_wrapper.task_distribution import TASKS
from traffic_tasks.check_achievable import STYLES, Driver
from traffic_tasks.environment import ONE_CAR, make_env, time_limit
from traffic_tasks.overtake_all import make_overtake_env


class TrafficTasksTest(unittest.TestCase):
    def setUp(self):
        self.env = make_env()
        self.addCleanup(self.env.close)

    def test_starts_are_varied_and_safe(self):
        cars, lanes, behind, spreads = set(), set(), [], []
        for seed in range(200):
            self.env.reset(seed=seed)
            base, ego = self.env.base, self.env.base.highway.vehicle
            cars.add(len(base.traffic))
            lanes.add(int(ego.lane_index[2]))
            behind.append(np.mean([car.position[0] < ego.position[0] for car in base.traffic]))
            speeds = [car.speed for car in base.traffic]
            self.assertTrue(11 <= min(speeds) and max(speeds) <= 19)
            spreads.append(max(speeds) - min(speeds))
            for car in base.traffic:
                if car.lane_index[2] == ego.lane_index[2]:
                    self.assertGreaterEqual(abs(car.position[0] - ego.position[0]) - 5, 8)
        self.assertEqual((cars, lanes), ({3, 4, 5, 6, 7, 8}, {0, 1, 2}))
        self.assertTrue(0.4 < np.mean(behind) < 0.6)
        self.assertTrue(np.mean(spreads) > 1.5 and max(spreads) <= 4)

    def test_tasks_are_random_legal_and_repeat_with_the_seed(self):
        counts = dict.fromkeys((*TASKS, 'static'), 0)
        for seed in range(400):
            first, _ = self.env.reset(seed=seed)
            draw, base = self.env.draws[0], self.env.base
            counts[draw['slot']] += 1
            self.assertTrue(0 <= base.goal_lane <= 2)
            self.assertEqual(self.env.timeout, time_limit(base.scenario, base.distance_to_goal()))
            self.assertAlmostEqual(self.env.timeout, 15 + 0.2 * base.distance_to_goal(), delta=0.051)
            if draw['car_id'] is not None:
                self.assertIs(base.highway.road.vehicles[draw['car_id']], base.anchor)
                self.assertTrue(base.can_host(base.anchor, draw['slot']))
                lane, x = base.goal_place(base.anchor, draw['slot'])
                self.assertEqual(lane, base.goal_lane)
                self.assertAlmostEqual(x, base.goal_position[0])
            again, _ = self.env.reset(seed=seed)
            self.assertEqual(draw, self.env.draws[0])
            for key in first:
                np.testing.assert_array_equal(first[key], again[key])
        self.assertTrue(50 < counts['static'] < 110)
        self.assertTrue(all(counts[task] > 30 for task in TASKS), counts)

    def test_a_wall_of_cars_is_not_open(self):
        self.env.reset(seed=next(s for s in range(50) if len((self.env.reset(seed=s), self.env.base.traffic)[1]) >= 3))
        base, ego = self.env.base, self.env.base.highway.vehicle
        for lane, car in enumerate(base.traffic[:3]):
            car.position = np.array([ego.position[0] + 40.0, 4.0 * lane])
            car.on_state_update()
        base.highway.road.vehicles = [ego, *base.traffic[:3]]
        self.assertFalse(base.open_road()[:, 120 + 50:].any())
        self.assertTrue(base.open_road()[:, 120 + 20].all())
        base.traffic[2].position[0] += 40
        self.assertTrue(base.open_road()[2, 120 + 60])

    def test_only_crashes_and_timeouts_end_an_episode(self):
        """Scripted driving: tasks follow each other past six, traffic stays near, the rewards add up."""
        most, violations, kept_going, far = 0, 0, 0, []
        for seed in range(12):
            obs, _ = self.env.reset(seed=seed)
            driver, total, ended, rng = Driver(self.env, STYLES[3]), 0.0, False, np.random.default_rng(seed)
            while not ended and self.env.task_index < 15:
                action = int(rng.integers(5)) if rng.random() < 0.03 else driver.action()
                obs, reward, ended, truncated, info = self.env.step(action)
                total += reward
                violations += info['is_route_violation']
                kept_going += info['is_route_violation'] and not ended
                self.assertFalse(truncated)
                self.assertEqual(ended, info['is_collision'] or info['is_timeout'])
                self.assertAlmostEqual(reward, sum(info['reward_components'].values()))
                self.assertTrue(self.env.observation_space.contains(obs))
                ego = self.env.base.highway.vehicle
                others = [c for c in self.env.base.traffic if c is not self.env.base.anchor]
                far.append(any(abs(c.position[0] - ego.position[0]) > 140 for c in others))
            if ended and info['is_timeout']:
                self.assertAlmostEqual(self.env.base.highway.time - self.env.task_started_at, self.env.timeout, places=6)
            self.assertAlmostEqual(total, sum(self.env.totals.values()), places=6)
            most = max(most, self.env.task_index)
        self.assertGreater(most, 6)
        self.assertLess(np.mean(far), 0.05)
        self.assertGreater(violations, 0)
        self.assertGreater(kept_going, 0)

    def test_moving_back_along_the_road_changes_nothing_ego_sees(self):
        self.env.reset(seed=4)
        base = self.env.base
        while base.keep_traffic_near():
            pass
        for car in base.highway.road.vehicles:
            car.position[0] += 6000
            car.on_state_update()
        base.episode_origin[0] += 6000
        if base.static_waypoint is not None:
            base.static_waypoint[0] += 6000
        base._update_goal()
        before = self.env._observation()
        self.assertTrue(base.keep_traffic_near())
        self.assertLess(base.highway.vehicle.position[0], 2000)
        for key, value in self.env._observation().items():
            np.testing.assert_allclose(value, before[key], atol=1e-5)

    def test_reward_has_no_route_cost_or_preferred_speed(self):
        self.env.reset(seed=11)
        base = self.env.base
        before = base.distance_to_goal()
        _, _, _, _, info = self.env.step(3)
        weights, parts = self.env.weights, info['reward_components']
        self.assertAlmostEqual(parts['progress'], weights['progress'] * (before - base.distance_to_goal()))
        self.assertEqual(set(parts), {'done', 'crash', 'timeout', 'violation', 'time', 'in_goal', 'progress', 'risk'})

    def test_inputs_match_the_one_car_model(self):
        self.assertEqual(PPO.load(ONE_CAR.with_suffix('.zip'), device='cpu').observation_space, self.env.observation_space)


class SamplerTest(unittest.TestCase):
    """The task draw of task_choice 'exact' with check_feasible (the defaults)."""

    def test_first_tasks_keep_the_drawn_task(self):
        env = make_env(scenario={'check_feasible': False})  # The mix does not depend on the check; this is faster.
        self.addCleanup(env.close)
        counts = dict.fromkeys((*TASKS, 'static'), 0)
        for seed in range(3000):
            env.reset(seed=seed)
            draw = env.draws[0]
            self.assertEqual(draw['slot'], draw['wanted_slot'])
            counts[draw['slot']] += 1
        # 20% STATIC and 80/6 = 13.3% each: well inside 4 standard errors at 3,000 draws.
        self.assertAlmostEqual(counts['static'] / 3000, 0.2, delta=0.03)
        for task in TASKS:
            self.assertAlmostEqual(counts[task] / 3000, 0.8 / 6, delta=0.025, msg=counts)

    def test_the_check_leaves_the_world_alone_and_repeats_with_the_seed(self):
        env, plain = make_env(), make_env(scenario={'check_feasible': False})
        self.addCleanup(env.close)
        self.addCleanup(plain.close)
        for seed in range(8):
            env.reset(seed=seed)
            draw = dict(env.draws[0])
            positions = [car.position.copy() for car in env.base.highway.road.vehicles]
            self.assertTrue(draw['checked_feasible'])
            env.reset(seed=seed)
            self.assertEqual(draw, env.draws[0])
            np.testing.assert_array_equal(positions, [car.position for car in env.base.highway.road.vehicles])
            plain.reset(seed=seed)  # Without a rejection, the check changes neither the task nor the scene.
            if env.infeasible_rejected == 0 and env.scene_redraws == 0:
                self.assertEqual(draw['slot'], plain.draws[0]['slot'])
                np.testing.assert_array_equal(positions, [car.position for car in plain.base.highway.road.vehicles])

    def test_a_task_without_a_host_is_owed_and_served_later(self):
        env = make_env(scenario={'check_feasible': False})
        self.addCleanup(env.close)
        env.reset(seed=3)
        host = env._host
        env._host = lambda task: False if task == 'left' and not getattr(env, 'released', False) else host(task)
        tasks = iter(['left', 'front'])
        env._sample_task = lambda: next(tasks)
        env._draw()
        self.assertEqual((env.draws[-1]['slot'], env.owed), ('front', ['left']))
        env.released = True
        env._draw()
        self.assertEqual((env.draws[-1]['slot'], env.owed), ('left', []))

    def test_the_first_version_is_still_available(self):
        env = make_env(scenario={'task_choice': 'substitute', 'check_feasible': False})
        self.addCleanup(env.close)
        swapped = 0
        for seed in range(300):
            env.reset(seed=seed)
            swapped += env.draws[0]['slot'] != env.draws[0]['wanted_slot']
        self.assertGreater(swapped, 0)


class OvertakeAllTest(unittest.TestCase):
    def test_every_car_starts_ahead_and_ends_overtaken(self):
        env, successes = make_overtake_env(), 0
        self.addCleanup(env.close)
        for seed in range(12):
            env.reset(seed=seed)
            driver, ended, ego = Driver(env, STYLES[0]), False, env.base.highway.vehicle
            self.assertTrue(all(car.position[0] > ego.position[0] for car in env.base.traffic))
            self.assertFalse(env.overtaken)
            while not ended and not env.all_overtaken and env.base.highway.time < 120:
                before, target, passing = set(env.overtaken), env.base.anchor, env.current_task.is_pass
                _, _, ended, _, info = env.step(driver.action())
                self.assertLessEqual(before, env.overtaken)
                for car in env.overtaken - before:
                    self.assertGreaterEqual(ego.position[0] - car.position[0], 14.9)
                    self.assertTrue(car is not target or not passing or info['is_success'])
                if env.current_task.is_pass and not ended and not info['is_success']:
                    self.assertNotIn(env.base.anchor, before)
            successes += env.all_overtaken and not ended
        self.assertGreater(successes, 3)


if __name__ == '__main__':
    unittest.main()
