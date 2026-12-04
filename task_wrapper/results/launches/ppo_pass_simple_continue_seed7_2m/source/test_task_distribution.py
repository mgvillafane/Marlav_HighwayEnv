import json
import unittest
from copy import deepcopy
import numpy as np
import torch
from stable_baselines3 import PPO
from task_wrapper.demo import ROOT
from task_wrapper.experiment import make_sequence_env
from task_wrapper.task_distribution import TOKENS, TaskEmbeddingExtractor, validate_distribution
from task_wrapper.train import initialize_policy


class DistributionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.source = ROOT / 'task_wrapper/models/ppo_pass_simple_scratch_seed7_1m_20261130.zip'
        self.meta = json.loads(self.source.with_suffix('.json').read_text())
        self.config = deepcopy(self.meta['environment'])
        self.settings = json.loads((ROOT / 'task_wrapper/sampled_tasks.json').read_text())
        self.config['goal_config']['task_distribution'] = self.settings

    def test_seeded_sampling_and_forced_legal_plans(self):
        env = make_sequence_env(self.config)
        self.addCleanup(env.close)
        counts = np.zeros(3)
        for seed in range(120):
            obs, info = env.reset(seed=seed)
            counts[env.plan_index] += 1
            self.assertTrue(env.observation_space.contains(obs))
            again, _ = env.reset(seed=seed)
            for key in obs:
                np.testing.assert_array_equal(obs[key], again[key])
        np.testing.assert_allclose(counts / counts.sum(), [.5, .25, .25], atol=.13)
        for plan in range(3):
            for side in ('left', 'right'):
                obs, info = env.reset(seed=7, options={'plan_index': plan, 'passing_side': side})
                self.assertEqual(info['sampled_plan'], self.settings['plans'][plan]['name'])
                self.assertEqual(obs['active_task_token'][0], TOKENS.index('back'))
                self.assertEqual(len(env.tasks), 4)

    def test_embedding_transfer_learning_and_reload(self):
        import tempfile
        from pathlib import Path
        env = make_sequence_env(self.config)
        self.addCleanup(env.close)
        params = deepcopy(self.meta['ppo_config'])
        params.pop('learning_rate_schedule', None)
        params.update(n_steps=32, batch_size=32, n_epochs=2)
        params['policy_kwargs']['features_extractor_class'] = TaskEmbeddingExtractor
        model, initialization = initialize_policy(env, params, self.config, seed=7,
                                                  source_path=self.source, source_metadata=self.meta)
        self.assertTrue(initialization['action_and_value_preservation_verified'])
        self.assertEqual(model.policy.features_extractor.features_dim, 116)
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

    def test_invalid_distribution_rejected(self):
        self.settings['plans'][0]['probability'] = -1
        with self.assertRaises(ValueError):
            validate_distribution(self.settings)


if __name__ == '__main__':
    unittest.main()
