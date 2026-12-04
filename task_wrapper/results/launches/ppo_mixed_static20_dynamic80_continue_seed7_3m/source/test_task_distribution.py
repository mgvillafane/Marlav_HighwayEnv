"""Random-task contracts: draws, deadlines, transitions, embeddings and training."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from task_wrapper import RelativeTask
from task_wrapper.check_task_reachability import FeasibilityDriver, place_initial_state, verify
from task_wrapper.demo import ROOT
from task_wrapper.experiment import make_sequence_env
from task_wrapper.task_distribution import TASKS, TOKENS, TaskEmbeddingExtractor, validate_distribution
from task_wrapper.train import initialize_policy


class DistributionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.source = ROOT / 'task_wrapper/models/ppo_pass_simple_scratch_seed7_1m_20261130.zip'
        self.meta = json.loads(self.source.with_suffix('.json').read_text())
        self.config = deepcopy(self.meta['environment'])
        self.settings = json.loads((ROOT / 'task_wrapper/sampled_tasks.json').read_text())
        self.config['goal_config']['task_distribution'] = self.settings

    def environment(self):
        env = make_sequence_env(self.config)
        self.addCleanup(env.close)
        env.reset(seed=7)
        return env

    def test_initial_draw_is_random_legal_and_seed_reproducible(self):
        env = self.environment()
        counts = dict.fromkeys(TASKS, 0)
        for seed in range(180):
            obs, info = env.reset(seed=seed)
            counts[env.current_task.slot] += 1
            self.assertEqual(len(info['sampled_tasks']), 1)
            self.assertEqual(info['completed_tasks'], 0)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertNotIn('task_tokens', obs)
            self.assertEqual(int(env.base.anchor.lane_index[2]), 1)
            again, _ = env.reset(seed=seed)
            for key in obs:
                np.testing.assert_array_equal(obs[key], again[key])
        self.assertTrue(all(10 < count < 50 for count in counts.values()), counts)

    def test_six_draws_with_replacement_one_completion_per_step_no_world_reset(self):
        env = self.environment()
        place_initial_state(env, 'pass_left', 'pass_left', 15)
        env.task_rng = Mock()
        env.task_rng.integers.return_value = TASKS.index('pass_left')
        road, ego, target = env.base.highway.road, env.base.highway.vehicle, env.base.anchor
        for index in range(6):
            obs, reward, done, truncated, info = env.step(1)
            self.assertEqual(info['completed_tasks'], index + 1)
            self.assertEqual(len(info['sampled_tasks']), min(index + 2, 6))
            self.assertEqual(done, index == 5)
            self.assertFalse(truncated)
            self.assertIs(env.base.highway.road, road)
            self.assertIs(env.base.highway.vehicle, ego)
            self.assertIs(env.base.anchor, target)
            self.assertAlmostEqual(reward, sum(info['reward_components'].values()))
            self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.task_rng.integers.call_count, 5)
        self.assertTrue(info['is_success'])
        self.assertEqual(obs['active_task_token'][0], TOKENS.index('done'))
        self.assertEqual(info['completed_tasks'], 6)

    def test_individual_timeout_ends_episode_without_sampling_another_task(self):
        env = self.environment()
        place_initial_state(env, 'back', 'left', 15)
        total = 0
        for index in range(200):
            _, reward, done, truncated, info = env.step(1)
            total += reward
            self.assertEqual(done, False)
            self.assertEqual(truncated, index == 199)
        self.assertTrue(info['is_task_timeout'])
        self.assertTrue(info['is_timeout'])
        self.assertFalse(info['is_success'])
        self.assertEqual(info['completed_tasks'], 0)
        self.assertEqual(len(info['sampled_tasks']), 1)
        self.assertAlmostEqual(info['task_elapsed_seconds'], 20)
        self.assertAlmostEqual(total, sum(info['episode_reward_components'].values()))
        self.assertEqual(info['episode_reward_components']['timeout'], -10)
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(1)

    def test_success_at_deadline_resets_next_task_clock(self):
        env = self.environment()
        place_initial_state(env, 'back', 'back', 15)
        env.base.highway.time = 19.5
        env.task_rng = Mock()
        env.task_rng.integers.return_value = TASKS.index('left')
        for _ in range(5):
            _, _, done, truncated, info = env.step(1)
        self.assertFalse(done or truncated or info['is_task_timeout'])
        self.assertTrue(info['task_completed'])
        self.assertEqual(info['completed_tasks'], 1)
        self.assertAlmostEqual(info['task_time_remaining'], 20)
        self.assertAlmostEqual(info['sampled_tasks'][-1]['deadline'], 40)
        for _ in range(200):
            _, _, done, truncated, info = env.step(1)
        self.assertTrue(truncated and info['is_task_timeout'])
        self.assertAlmostEqual(env.base.highway.time, 40)
        self.assertEqual(info['completed_tasks'], 1)

    def test_random_episode_can_continue_past_old_60_second_limit(self):
        env = self.environment()
        self.assertGreater(env.base.highway.config['duration'], 120)
        env.base.highway.time = 61
        place_initial_state(env, 'back', 'left', 15)
        _, _, done, truncated, info = env.step(1)
        self.assertFalse(done or truncated)
        self.assertAlmostEqual(info['task_time_remaining'], 19.9)

    def test_pass_approach_and_lane_constraint_and_bounded_success(self):
        for task in ('pass_left', 'pass_right'):
            env = self.environment()
            place_initial_state(env, 'right' if task == 'pass_left' else 'left', task, 15)
            _, _, done, truncated, info = env.step(1)
            self.assertFalse(done or truncated or info['is_route_violation'])
            # Enter the selected lane, then depart before reaching PASS clearance.
            ego = env.base.highway.vehicle
            lane = 0 if task == 'pass_left' else 2
            ego.position = np.array([env.base.anchor.position[0] - 15, 4.0 * lane])
            ego.on_state_update()
            ego.target_lane_index = ego.lane_index
            env._activate(RelativeTask(1, task))
            self.assertTrue(env.base.pass_lane_entered)
            ego.position[1] = 4.0
            ego.on_state_update()
            ego.target_lane_index = ego.lane_index
            _, _, done, truncated, info = env.step(1)
            self.assertTrue(done and info['is_route_violation'])
        env = self.environment()
        place_initial_state(env, 'pass_left', 'pass_left', 15)
        env.base.highway.vehicle.position[0] = env.base.anchor.position[0] + 100
        self.assertFalse(env.base.in_slot())

    def test_all_36_task_transitions_have_native_action_witnesses(self):
        result = verify(self.config, boundary_cases=False)
        self.assertTrue(result['passed'], [row for row in result['cases'] if not row['success']])
        self.assertEqual(result['scenarios'], 72)
        self.assertLess(result['max_seconds'], 20)

    def test_six_different_tasks_without_repositioning_between_completions(self):
        env = self.environment()
        lane, lead = place_initial_state(env, 'back', 'back', 15)
        following = ('front', 'pass_right', 'left', 'back', 'pass_left')
        env.task_rng = Mock()
        env.task_rng.integers.side_effect = [TASKS.index(task) for task in following]
        road, ego, target = env.base.highway.road, env.base.highway.vehicle, env.base.anchor
        done = False
        driver = FeasibilityDriver(env, lane, lead, env.current_task.slot)
        while not done:
            _, _, terminated, truncated, info = env.step(driver.action(env))
            done = terminated or truncated
            self.assertIs(env.base.highway.road, road)
            self.assertIs(env.base.highway.vehicle, ego)
            self.assertIs(env.base.anchor, target)
            if info['task_completed'] and not done:
                driver = FeasibilityDriver(env, int(ego.lane_index[2]), ego.position[0] - target.position[0],
                                           env.current_task.slot)
        self.assertTrue(info['is_success'], info)
        self.assertEqual([event['slot'] for event in info['task_history']], ['back', *following])
        self.assertTrue(all(event['task_seconds'] <= 20 for event in info['task_history']))

    def test_embedding_transfer_learning_and_reload(self):
        env = self.environment()
        params = deepcopy(self.meta['ppo_config'])
        params.pop('learning_rate_schedule', None)
        params.update(n_steps=32, batch_size=32, n_epochs=2)
        params['policy_kwargs']['features_extractor_class'] = TaskEmbeddingExtractor
        model, initialization = initialize_policy(env, params, self.config, seed=7,
                                                  source_path=self.source, source_metadata=self.meta)
        self.assertTrue(initialization['action_and_value_preservation_verified'])
        self.assertEqual(model.policy.features_extractor.features_dim, 86)
        table = model.policy.features_extractor.extractors['active_task_token'].embedding.weight
        before = table.detach().clone()
        model.learn(total_timesteps=128)
        self.assertFalse(torch.equal(before, table))
        obs, _ = env.reset(seed=7)
        with tempfile.TemporaryDirectory(dir=ROOT / 'task_wrapper/results') as directory:
            path = Path(directory) / 'model.zip'
            model.save(path)
            restored = PPO.load(path, env=env)
            np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0], restored.predict(obs, deterministic=True)[0])

    def test_old_plans_and_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):
            validate_distribution({'plans': []})
        for key, value in (('tasks_per_episode', 0), ('tasks_per_episode', True),
                           ('task_timeout_seconds', float('nan')), ('task_timeout_seconds', -1),
                           ('tasks', ['back']), ('sampling', 'plans')):
            settings = {**self.settings, key: value}
            with self.assertRaises(ValueError):
                validate_distribution(settings)

    def test_cli_training_evaluation_and_serializable_metadata(self):
        from task_wrapper import train
        with tempfile.TemporaryDirectory(dir=ROOT / 'task_wrapper/results') as directory:
            arguments = ['task_wrapper.train', '--run-name', 'smoke', '--init-model', str(self.source),
                         '--task-distribution', str(ROOT / 'task_wrapper/sampled_tasks.json'),
                         '--hyperparameters', 'conservative', '--timesteps', '128',
                         '--num-envs', '1', '--rollout-steps', '32', '--eval-episodes', '2', '--eval-every', '64']
            with patch.object(train, 'ROOT', Path(directory)), patch('sys.argv', arguments):
                train.main()
            output = Path(directory) / 'task_wrapper/results/smoke'
            metadata = json.loads((output / 'run.json').read_text())
            self.assertEqual(metadata['status'], 'trained')
            self.assertEqual(metadata['task'], 'random_relative_tasks')
            self.assertNotIn('sequence', metadata)
            self.assertEqual(metadata['total_lifetime_timesteps'], 1000128)
            self.assertEqual(metadata['random_tasks']['tasks_per_episode'], 6)
            self.assertEqual(metadata['random_tasks']['task_timeout_seconds'], 20)
            result = json.loads((output / 'evaluation.json').read_text())
            self.assertFalse(result['balanced_explicit_sides'])
            self.assertEqual(set(result['task_summary']), set(TASKS))
            logged = [json.loads(line) for line in (output / 'task_events.jsonl').read_text().splitlines()]
            self.assertTrue(logged)
            self.assertEqual(logged[0]['event'], 'sampled')
            self.assertIn(logged[0]['slot'], TASKS)


if __name__ == '__main__':
    unittest.main()
