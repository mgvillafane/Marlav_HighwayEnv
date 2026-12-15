"""Train from random weights with the MDPPO settings (crosscheck's `mdppo`: RLlib's PPO loss and defaults):

    python -B -m traffic_tasks.train --run-name mdppo_seed7

Everything goes to traffic_tasks/results/<run-name>/. The same command with --resume continues a stopped run from
its last checkpoint. --reward '{"crash": 2}' changes reward weights for a comparison, and --scenario '{"cars": [8, 8]}'
the training traffic; the periodic checks use the standard scenario, but keep {"hide_guidance": true} and
{"hide_hints": true}, which change the inputs. A curriculum: --reward-after '{...}' with
--switch-at N trains with --reward until N decisions, then with --reward-after (both as changes from the default
weights), with a fresh optimizer state at the switch, as Track B's success-first stage did (crosscheck/train.py).
"""
import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
import time

from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv
import torch

from baseline_dynamic_waypoint.dropout_policy import DropoutMultiInputPolicy
from crosscheck.rllib_ppo import RLlibStylePPO
from crosscheck.setups import ppo_for
from task_wrapper.mixed_goals import MixedTaskEmbeddingExtractor
from traffic_tasks.environment import load_configuration, make_env
from traffic_tasks.evaluate import evaluate

ENDINGS = ('is_collision', 'is_timeout', 'completed_tasks', 'failed_task')


def worker(reward, scenario, log):
    torch.set_num_threads(1)
    return Monitor(make_env(reward, scenario), log, info_keywords=ENDINGS, override_existing=False)


class Checks(BaseCallback):
    """Every `every` decisions: save a checkpoint and drive the monitoring seeds (never the final test)."""
    def __init__(self, directory, every, episodes, scenario=None):
        super().__init__()
        self.directory, self.every, self.episodes, self.scenario = directory, every, episodes, scenario

    def _on_training_start(self):
        self.next, self.started, self.first = self.num_timesteps + self.every, time.perf_counter(), self.num_timesteps

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        recent = self.model.ep_info_buffer
        if recent:
            for key in ENDINGS[:3]:
                self.logger.record(f'training/{key}', sum(e[key] for e in recent) / len(recent))
        if self.num_timesteps >= self.next:
            self.next += self.every
            self.check()

    def check(self):
        self.model.save(self.directory / f'checkpoint_{self.num_timesteps}')
        result = evaluate(self.model, episodes=self.episodes, scenario=self.scenario)
        (self.directory / f'monitoring_{self.num_timesteps}.json').write_text(json.dumps(result) + '\n')
        for key, value in result['summary'].items():
            self.logger.record(f'monitoring/{key}', value)
        speed = (self.num_timesteps - self.first) / (time.perf_counter() - self.started)
        print(f'{self.num_timesteps:,} ({speed:.0f}/s): '
              + ', '.join(f'{key} {value:.2f}' for key, value in result['summary'].items()), flush=True)


class RewardSwitch(BaseCallback):
    """At `at` decisions: every environment gets `weights`, and the optimizer starts fresh. A run resumed past the
    switch gets the weights at once (its saved optimizer state is already from after the switch)."""
    def __init__(self, at, weights):
        super().__init__()
        self.at, self.weights, self.done = at, weights, False

    def _on_training_start(self):
        if self.num_timesteps >= self.at:
            self.training_env.env_method('set_reward_weights', self.weights)
            self.done = True
            print(f'{self.num_timesteps:,}: resumed after the switch; reward {self.weights}', flush=True)

    def _on_rollout_start(self):
        if not self.done and self.num_timesteps >= self.at:
            self.training_env.env_method('set_reward_weights', self.weights)
            self.model.policy.optimizer.state = defaultdict(dict)
            self.done = True
            print(f'{self.num_timesteps:,}: reward switched to {self.weights}; fresh optimizer', flush=True)

    def _on_step(self):
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--timesteps', type=int, default=10_000_000)
    parser.add_argument('--eval-every', type=int, default=500_000)
    parser.add_argument('--eval-episodes', type=int, default=50)
    parser.add_argument('--reward', type=json.loads, help='JSON with reward weights to change.')
    parser.add_argument('--scenario', type=json.loads, help='JSON with scenario settings to change.')
    parser.add_argument('--ppo', type=json.loads, help='JSON with PPO settings to change from mdppo (see ppo_parts/). '
                        'learning_rate_final makes the rate fall linearly to it; dropout_rate sets the network dropout.')
    parser.add_argument('--iv', help='The one setting this run changes against its control (recorded in run.json).')
    parser.add_argument('--control-run', help='The run it is compared with (recorded in run.json).')
    parser.add_argument('--reward-after', type=json.loads, help='JSON with reward weight changes used from --switch-at on.')
    parser.add_argument('--switch-at', type=int, help='Decisions after which --reward-after replaces --reward.')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    directory = Path(__file__).with_name('results') / args.run_name
    checkpoints = sorted(directory.glob('checkpoint_*.zip'), key=lambda path: int(path.stem.split('_')[1]))
    if directory.exists() and not args.resume:
        parser.error(f'{directory} exists; choose another --run-name, or --resume.')
    if args.resume and not checkpoints:
        parser.error('Nothing to resume: no checkpoint found.')
    if (args.reward_after is None) != (args.switch_at is None):
        parser.error('--reward-after and --switch-at go together.')
    if args.resume and (directory / 'run.json').exists():  # A resumed run must keep the settings it started with.
        started = json.loads((directory / 'run.json').read_text(encoding='utf-8'))
        given = {'seed': args.seed, 'ppo_changes_from_mdppo': args.ppo or {},
                 'reward_change': args.reward or {}, 'scenario_change': args.scenario or {},
                 'reward_after': args.reward_after, 'switch_at': args.switch_at}
        recorded_start = {'seed': started['seed'], 'ppo_changes_from_mdppo': started['ppo_changes_from_mdppo'],
                          'reward_change': started.get('reward_change', given['reward_change']),
                          'scenario_change': started.get('scenario_change', given['scenario_change']),
                          'reward_after': started.get('reward_after'), 'switch_at': started.get('switch_at')}
        if given != recorded_start:
            parser.error(f'--resume with other settings than run.json: {given} vs {recorded_start}')
        configuration = load_configuration(reward=args.reward, scenario=args.scenario)
        if configuration['goal_config']['traffic_reward'] != started['environment']['goal_config']['traffic_reward']:
            parser.error('--resume with another --reward than run.json records.')
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    set_random_seed(args.seed)
    settings, workers = ppo_for('mdppo')
    changes = dict(args.ppo or {})
    final_rate = changes.pop('learning_rate_final', None)
    if 'dropout_rate' in changes:
        settings['policy_kwargs'] = {**settings['policy_kwargs'], 'dropout_rate': changes.pop('dropout_rate')}
    unknown = set(changes) - set(settings) - {'target_kl'}
    if unknown:
        parser.error(f'Unknown PPO settings: {sorted(unknown)}')
    settings.update(changes)
    recorded = {**settings, **({'learning_rate_final': final_rate} if final_rate is not None else {})}
    part = len(list(directory.glob('log*')))
    log = directory / f'log{part}'
    log.mkdir()
    vec = SubprocVecEnv([partial(worker, args.reward, args.scenario, str(log / f'episodes{i}')) for i in range(workers)],
                        start_method='spawn')
    try:
        if args.resume:
            model = RLlibStylePPO.load(checkpoints[-1], env=vec, device='cpu')
            vec.seed(args.seed + 1000 * part)  # New episodes, not the first ones again.
        else:
            vec.seed(args.seed)
            (directory / 'run.json').write_text(json.dumps({
                'seed': args.seed, 'timesteps': args.timesteps, 'num_envs': workers, 'ppo': recorded,
                'ppo_changes_from_mdppo': args.ppo or {}, 'iv': args.iv, 'control_run': args.control_run,
                'reward_change': args.reward or {}, 'scenario_change': args.scenario or {},
                'reward_after': args.reward_after, 'switch_at': args.switch_at,
                'reward_after_weights': None if args.reward_after is None else
                load_configuration(reward=args.reward_after)['goal_config']['traffic_reward'],
                'environment': load_configuration(reward=args.reward, scenario=args.scenario)}, indent=1) + '\n', encoding='utf-8')
            settings['policy_kwargs']['features_extractor_class'] = MixedTaskEmbeddingExtractor
            if final_rate is not None:  # Linear from learning_rate to learning_rate_final over the whole run.
                start = settings['learning_rate']
                settings['learning_rate'] = lambda remaining: final_rate + (start - final_rate) * remaining
            model = RLlibStylePPO(DropoutMultiInputPolicy, vec, seed=args.seed, verbose=0, **settings)
        model.set_logger(configure(str(log), ['csv', 'tensorboard']))
        inputs = {key: value for key, value in (args.scenario or {}).items() if key in ('hide_guidance', 'hide_hints')}
        checks = Checks(directory, args.eval_every, args.eval_episodes, inputs or None)
        if args.switch_at is not None:
            after = load_configuration(reward=args.reward_after)['goal_config']['traffic_reward']
            checks = CallbackList([RewardSwitch(args.switch_at, after), checks])
        print(f'{args.run_name}: from {model.num_timesteps:,} to {args.timesteps:,} decisions, {workers} environments, '
              f'{model.policy.features_extractor.features_dim} inputs', flush=True)
        model.learn(args.timesteps - model.num_timesteps, callback=checks, reset_num_timesteps=not args.resume)
        model.save(directory / 'final')
        print(f'finished: {model.num_timesteps:,} decisions', flush=True)
    finally:
        vec.close()


if __name__ == '__main__':
    main()
