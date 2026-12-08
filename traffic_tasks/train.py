"""Train one seed through both rounds:  python -B -m traffic_tasks.train --seed 7 --run-name base_seed7

Round 1 (success_first) starts from random weights; round 2 (crash_cost) starts from round 1's final model.
Everything goes to traffic_tasks/results/<run-name>/<round>/.
"""
import argparse
from functools import partial
import json
from pathlib import Path
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from task_wrapper.mixed_goals import MixedTaskEmbeddingExtractor
from traffic_tasks.environment import SETTINGS, load_configuration, make_env
from traffic_tasks.evaluate import evaluate

INFO = ('is_success', 'is_collision', 'is_timeout', 'is_route_violation', 'completed_tasks')
PPO_SETTINGS = dict(n_steps=1000, batch_size=500, n_epochs=3, gamma=0.99, gae_lambda=0.95, clip_range=0.1,
                    ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.01)


def worker(round_name):
    torch.set_num_threads(1)
    return Monitor(make_env(round_name), info_keywords=INFO)


class Checks(BaseCallback):
    """Save and evaluate every `every` decisions on the monitoring seeds (never the final test)."""
    def __init__(self, directory, every, episodes):
        super().__init__()
        self.directory, self.every, self.episodes, self.last = directory, every, episodes, 0

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.model.ep_info_buffer:
            for key in INFO:
                self.logger.record(f'training/{key}',
                                   sum(e[key] for e in self.model.ep_info_buffer) / len(self.model.ep_info_buffer))
        if self.num_timesteps - self.last >= self.every:
            self.last = self.num_timesteps
            self.check()

    def check(self):
        self.model.save(self.directory / f'checkpoint_{self.num_timesteps}')
        result = evaluate(self.model, episodes=self.episodes)
        (self.directory / f'monitoring_{self.num_timesteps}.json').write_text(json.dumps(result) + '\n')
        for key, value in result['summary'].items():
            self.logger.record(f'monitoring/{key}', value)
        print(f'{self.num_timesteps:,}: {json.dumps(result["summary"])}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--timesteps', type=int, help='Per round; default from settings.json.')
    parser.add_argument('--eval-every', type=int, default=250000)
    parser.add_argument('--eval-episodes', type=int, default=100)
    args = parser.parse_args()
    run = Path(__file__).with_name('results') / args.run_name
    run.mkdir(parents=True)  # An existing run is never overwritten.
    torch.set_num_threads(1)
    settings, previous = json.loads(SETTINGS.read_text(encoding='utf-8')), None
    for name, round_settings in settings['rounds'].items():
        directory = run / name
        directory.mkdir()
        steps = args.timesteps or round_settings['timesteps']
        first, last = round_settings['learning_rate']
        vec = SubprocVecEnv([partial(worker, name)] * args.num_envs, start_method='spawn')
        try:
            model = PPO('MultiInputPolicy', vec, seed=args.seed, device='cpu', **PPO_SETTINGS,
                        learning_rate=lambda remaining, a=first, b=last: b + (a - b) * remaining,
                        policy_kwargs={'net_arch': {'pi': [256, 256], 'vf': [256, 256]},
                                       'features_extractor_class': MixedTaskEmbeddingExtractor})
            if previous is not None:
                model.policy.load_state_dict(previous)  # Weights only: the optimizer starts fresh.
            (directory / 'run.json').write_text(json.dumps({
                'seed': args.seed, 'round': name, 'timesteps': steps, 'num_envs': args.num_envs,
                'ppo': PPO_SETTINGS, 'settings': settings, 'environment': load_configuration(name)}, indent=1) + '\n')
            model.set_logger(configure(str(directory), ['csv', 'tensorboard']))
            checks, started = Checks(directory, args.eval_every, args.eval_episodes), time.perf_counter()
            model.learn(steps, callback=checks)
            model.save(directory / 'final')
            print(f'{name}: {model.num_timesteps:,} decisions in {time.perf_counter() - started:.0f} s', flush=True)
            previous = model.policy.state_dict()
        finally:
            vec.close()


if __name__ == '__main__':
    main()
