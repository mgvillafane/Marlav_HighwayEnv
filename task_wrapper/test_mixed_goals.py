"""Contracts for fixed waypoints, mixture sampling and pretrained PPO expansion."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3 import PPO

from task_wrapper import RelativeTask
from task_wrapper.demo import ROOT
from task_wrapper.experiment import make_sequence_env
from task_wrapper.mixed_goals import MIXED_TOKENS, MixedTaskEmbeddingExtractor, StaticWaypointTask
from task_wrapper.task_distribution import TASKS, TOKENS, TaskEmbeddingExtractor, validate_distribution
from task_wrapper.train import initialize_policy
from task_wrapper.transfer import source_observation


class MixedGoalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.source = ROOT / 'task_wrapper/models/ppo_random6_scratch_seed7_4m_best.zip'
        if cls.source.exists():
            cls.meta = json.loads(cls.source.with_suffix('.json').read_text())
            return
        # A fresh checkout has the fixed-task checkpoint, but not local training
        # outputs. Build an 86-feature source to exercise the same transfer contract.
        cls.meta = json.loads((ROOT / 'task_wrapper/models/ppo_pass_simple_scratch_seed7_1m_20261130.json').read_text())
        cls.meta.update(status='test_fixture', actual_timesteps=0, total_lifetime_timesteps=0)
        cls.meta['environment']['goal_config']['task_distribution'] = json.loads((ROOT / 'task_wrapper/sampled_tasks.json').read_text())
        cls.meta['ppo_config']['policy_kwargs']['features_extractor_class'] = 'task_wrapper.task_distribution.TaskEmbeddingExtractor'
        temporary = tempfile.TemporaryDirectory(dir=ROOT / 'task_wrapper/results')
        cls.addClassCleanup(temporary.cleanup)
        cls.source = Path(temporary.name) / 'source.zip'
        params = deepcopy(cls.meta['ppo_config'])
        params.pop('learning_rate_schedule', None)
        params.update(n_steps=32, batch_size=32, n_epochs=2)
        params['policy_kwargs']['features_extractor_class'] = TaskEmbeddingExtractor
        env = make_sequence_env(cls.meta['environment'])
        try:
            model, _ = initialize_policy(env, params, cls.meta['environment'], seed=7)
            model.save(cls.source)
        finally:
            env.close()
        cls.source.with_suffix('.json').write_text(json.dumps(cls.meta))

    def configuration(self, probability=0.2):
        config = deepcopy(self.meta['environment'])
        settings = json.loads((ROOT / 'task_wrapper/mixed_tasks.json').read_text())
        settings['static_probability'] = probability
        config['goal_config']['task_distribution'] = settings
        return config

    def environment(self, probability=0.2, *, count=6):
        config = self.configuration(probability)
        config['goal_config']['task_distribution']['tasks_per_episode'] = count
        env = make_sequence_env(config)
        self.addCleanup(env.close)
        return env

    def test_seeded_draws_follow_twenty_eighty_mixture(self):
        env = self.environment()
        counts = dict.fromkeys((*TASKS, 'static'), 0)
        for seed in range(2000):
            obs, info = env.reset(seed=seed)
            counts[info['task_kind']] += 1
            self.assertTrue(env.observation_space.contains(obs))
            if seed < 10:
                repeated, repeated_info = env.reset(seed=seed)
                self.assertEqual(info['sampled_tasks'], repeated_info['sampled_tasks'])
                for key in obs:
                    np.testing.assert_array_equal(obs[key], repeated[key])
        self.assertTrue(0.17 < counts['static'] / 2000 < 0.23, counts)
        self.assertTrue(all(0.10 < counts[task] / 2000 < 0.17 for task in TASKS), counts)

    def test_static_coordinates_do_not_follow_traffic_and_have_distinct_one_hot(self):
        env = self.environment(1.0)
        obs, _ = env.reset(seed=7)
        goal, anchor = env.base.goal_position.copy(), env.base.anchor.position.copy()
        np.testing.assert_array_equal(obs['slot'], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(obs['task_progress'], [0, 0, 0, 0, 0, 1])
        self.assertEqual(int(obs['active_task_token'][0]), MIXED_TOKENS.index('static'))
        for _ in range(10):
            obs, reward, terminated, truncated, info = env.step(1)
            self.assertFalse(terminated or truncated)
            np.testing.assert_array_equal(env.base.goal_position, goal)
            self.assertAlmostEqual(reward, sum(info['reward_components'].values()))
        self.assertGreater(env.base.anchor.position[0], anchor[0])

    def place_at_static_goal(self, env):
        base, ego = env.base, env.base.highway.vehicle
        ego.position = base.goal_position - np.array([3.0, 0.0])
        ego.heading = 0.0
        ego.speed = ego.target_speed = 25.0
        ego.speed_index = ego.speed_to_index(25.0)
        ego.on_state_update()
        ego.target_lane_index = ego.lane_index
        base.anchor.position[0] = base.goal_position[0] + 100
        base.anchor.on_state_update()
        base.previous_distance = base.distance_to_goal()
        base.previous_shaping_errors = base.shaping_errors()

    def test_static_is_drive_through_and_collision_still_prevents_completion(self):
        env = self.environment(1.0, count=1)
        env.reset(seed=7)
        self.place_at_static_goal(env)
        self.assertGreater(abs(env.base.highway.vehicle.speed - env.base.anchor.speed), 2)
        _, _, terminated, truncated, info = env.step(1)
        self.assertTrue(terminated and info['is_success'])
        self.assertFalse(truncated)
        self.assertEqual(info['completed_tasks'], 1)
        env.reset(seed=7)
        self.place_at_static_goal(env)
        env.base.highway.vehicle.crashed = True
        _, _, terminated, _, info = env.step(1)
        self.assertTrue(terminated and info['is_collision'])
        self.assertFalse(info['is_success'])
        self.assertEqual(info['completed_tasks'], 0)

    def test_static_handoff_keeps_world_and_resets_progress_and_deadline(self):
        env = self.environment(1.0)
        env.reset(seed=7)
        self.place_at_static_goal(env)
        road, ego, target = env.base.highway.road, env.base.highway.vehicle, env.base.anchor
        with patch.object(env, '_draw', wraps=env._draw):
            _, reward, terminated, truncated, info = env.step(1)
        self.assertFalse(terminated or truncated)
        self.assertTrue(info['task_completed'])
        self.assertEqual(info['completed_tasks'], 1)
        self.assertEqual(info['task_time_remaining'], 20)
        self.assertAlmostEqual(reward, sum(info['reward_components'].values()))
        self.assertIs(road, env.base.highway.road)
        self.assertIs(ego, env.base.highway.vehicle)
        self.assertIs(target, env.base.anchor)
        env._activate(RelativeTask(1, 'back'))
        self.assertIsNone(env.base.static_waypoint)
        old_goal = env.base.goal_position.copy()
        env.step(1)
        self.assertGreater(env.base.goal_position[0], old_goal[0])

    def test_static_task_times_out_at_twenty_seconds(self):
        env = self.environment(1.0)
        env.reset(seed=7)
        env.base.highway.time = 19.9
        _, reward, terminated, truncated, info = env.step(1)
        self.assertFalse(terminated)
        self.assertTrue(truncated and info['is_task_timeout'])
        self.assertEqual(info['completed_tasks'], 0)
        self.assertAlmostEqual(reward, sum(info['reward_components'].values()))

    def test_dynamic_only_matches_legacy_simulator_observations_and_rewards(self):
        mixed = self.environment(0.0)
        legacy = make_sequence_env(deepcopy(self.meta['environment']))
        self.addCleanup(legacy.close)
        for seed in range(6):
            a, _ = mixed.reset(seed=seed)
            b, _ = legacy.reset(seed=seed)
            for action in [1, 0, 1, 3, 1, 4, 2] * 4:
                for key, value in source_observation(a, legacy.observation_space).items():
                    np.testing.assert_array_equal(value, b[key])
                a, reward_a, done_a, trunc_a, info_a = mixed.step(action)
                b, reward_b, done_b, trunc_b, info_b = legacy.step(action)
                self.assertEqual((reward_a, done_a, trunc_a), (reward_b, done_b, trunc_b))
                self.assertEqual(info_a['task_kind'], info_b['task_kind'])
                if done_a or trunc_a:
                    break

    def test_pretrained_expansion_preserves_dynamic_outputs_and_static_embedding_can_learn(self):
        env = self.environment(0.0)
        params = deepcopy(self.meta['ppo_config'])
        params.pop('learning_rate_schedule', None)
        params.update(n_steps=32, batch_size=32, n_epochs=2)
        params['policy_kwargs']['features_extractor_class'] = MixedTaskEmbeddingExtractor
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        source = PPO.load(self.source, device='cpu')
        target, initialization = initialize_policy(env, params, self.configuration(0), seed=7,
            source_path=self.source, source_metadata=self.meta)
        self.assertTrue(initialization['action_and_value_preservation_verified'])
        self.assertEqual(initialization['old_features'], 86)
        self.assertEqual(initialization['new_features'], 88)
        table = target.policy.features_extractor.extractors['active_task_token'].embedding.weight
        old_table = source.policy.features_extractor.extractors['active_task_token'].embedding.weight
        torch.testing.assert_close(table[:len(TOKENS)], old_table, atol=0, rtol=0)
        seen = set()
        for seed in range(60):
            obs, info = env.reset(seed=seed)
            seen.add(info['task_kind'])
            old, _ = source.policy.obs_to_tensor(source_observation(obs, source.observation_space))
            new, _ = target.policy.obs_to_tensor(obs)
            source.policy.set_training_mode(False)
            target.policy.set_training_mode(False)
            with torch.no_grad():
                torch.testing.assert_close(source.policy.get_distribution(old).distribution.probs,
                                           target.policy.get_distribution(new).distribution.probs, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(source.policy.predict_values(old), target.policy.predict_values(new), atol=1e-5, rtol=1e-5)
        self.assertEqual(seen, set(TASKS))
        env.static_probability = 1.0
        before = table[-1].detach().clone()
        target.learn(total_timesteps=128)
        self.assertFalse(torch.equal(before, table[-1]))
        obs, _ = env.reset(seed=7)
        with tempfile.TemporaryDirectory(dir=ROOT / 'task_wrapper/results') as directory:
            path = Path(directory) / 'model.zip'
            target.save(path)
            restored = PPO.load(path, env=env, device='cpu')
            self.assertEqual(target.predict(obs, deterministic=True)[0], restored.predict(obs, deterministic=True)[0])
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), digest)

    def test_invalid_mixture_settings_are_rejected(self):
        settings = self.configuration()['goal_config']['task_distribution']
        for probability in (-0.1, 1.1, True, float('nan')):
            with self.assertRaises(ValueError):
                validate_distribution({**settings, 'static_probability': probability})
        with self.assertRaises(ValueError):
            validate_distribution({**settings, 'static_waypoint': {'distance_range': [1, 4], 'completion': 'drive_through'}})

    def test_checkpoint_resume_preserves_optimizer_and_trains_additional_steps(self):
        env = self.environment()
        params = {'learning_rate': 3e-5, 'n_steps': 32, 'batch_size': 32, 'n_epochs': 2,
            'gamma': 0.995, 'device': 'cpu',
            'policy_kwargs': {'features_extractor_class': MixedTaskEmbeddingExtractor,
                             'net_arch': {'pi': [32], 'vf': [32]}, 'dropout_rate': 0.0}}
        source, _ = initialize_policy(env, params, env.configuration, seed=7)
        source.learn(total_timesteps=64)
        optimizer = deepcopy(source.policy.optimizer.state_dict())
        weights = deepcopy(source.policy.state_dict())
        self.assertTrue(optimizer['state'])
        with tempfile.TemporaryDirectory(dir=ROOT / 'task_wrapper/results') as directory:
            checkpoint = Path(directory) / 'source.zip'
            source.save(checkpoint)
            source_meta = {'environment': env.configuration, 'actual_timesteps': 64, 'total_lifetime_timesteps': 128}
            resumed, initialization = initialize_policy(env, params, env.configuration, seed=7,
                source_path=checkpoint, source_metadata=source_meta, resume=True)
            self.assertFalse(initialization['optimizer_reset'])
            self.assertEqual(initialization['optimizer_updates_restored'], source._n_updates)
            self.assertEqual(initialization['lifetime_timesteps'], 128)
            self.assertEqual(resumed.num_timesteps, 64)
            for name, tensor in resumed.policy.state_dict().items():
                torch.testing.assert_close(tensor, weights[name], atol=0, rtol=0)
            restored = resumed.policy.optimizer.state_dict()
            self.assertEqual(optimizer['param_groups'], restored['param_groups'])
            for parameter, state in optimizer['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, restored['state'][parameter][name], atol=0, rtol=0)
            resumed.learn(total_timesteps=32, reset_num_timesteps=True)
            self.assertEqual(resumed.num_timesteps, 32)
            self.assertGreater(resumed._n_updates, source._n_updates)
            for parameter, state in optimizer['state'].items():
                self.assertGreater(resumed.policy.optimizer.state_dict()['state'][parameter]['step'], state['step'])

    def test_cli_mixed_training_and_separate_goal_type_tests(self):
        from task_wrapper import train
        with tempfile.TemporaryDirectory(dir=ROOT / 'task_wrapper/results') as directory:
            arguments = ['task_wrapper.train', '--run-name', 'mixed_smoke', '--init-model', str(self.source),
                '--task-distribution', str(ROOT / 'task_wrapper/mixed_tasks.json'),
                '--hyperparameters', 'conservative', '--learning-rate', '0.0001', '--final-learning-rate', '0.00003',
                '--gamma', '0.995', '--timesteps', '64', '--num-envs', '1', '--rollout-steps', '32',
                '--eval-episodes', '2', '--eval-every', '0', '--holdout-episodes', '2', '--goal-type-eval-episodes', '2']
            with patch.object(train, 'ROOT', Path(directory)), patch('sys.argv', arguments):
                train.main()
            output = Path(directory) / 'task_wrapper/results/mixed_smoke'
            metadata = json.loads((output / 'run.json').read_text())
            self.assertEqual(metadata['status'], 'trained')
            self.assertEqual(metadata['task'], 'mixed_static_dynamic_tasks')
            self.assertEqual(metadata['random_tasks']['total_inputs'], 88)
            self.assertEqual(metadata['ppo_config']['gamma'], 0.995)
            self.assertEqual(metadata['test_protocol']['status'], 'complete')
            static = json.loads((output / 'holdout_static.json').read_text())
            dynamic = json.loads((output / 'holdout_dynamic.json').read_text())
            self.assertEqual(static['observed_static_fraction'], 1)
            self.assertEqual(dynamic['observed_static_fraction'], 0)
            self.assertIn('static', static['task_summary'])


if __name__ == '__main__':
    unittest.main()
