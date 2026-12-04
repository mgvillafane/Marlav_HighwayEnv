"""Paired independent evaluation on six online random tasks per episode."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from task_wrapper.demo import ROOT
from task_wrapper.evaluate import evaluate
from task_wrapper.transfer import source_observation


class CompatiblePolicy:
    def __init__(self, model):
        self.model = model

    def predict(self, observation, deterministic=True):
        return self.model.predict(source_observation(observation, self.model.observation_space), deterministic=deterministic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='ppo_random6_tasks_embeddings_seed7_2m')
    parser.add_argument('--episodes', type=int, default=600)
    parser.add_argument('--seed', type=int, default=20000)
    parser.add_argument('--control-model', type=Path)
    args = parser.parse_args()
    if args.episodes <= 0 or args.episodes % 2:
        parser.error('Use a positive even number of episodes.')
    if Path(args.run).name != args.run:
        parser.error('Run must be a directory name.')
    torch.set_num_threads(1)
    directory = ROOT / 'task_wrapper/results' / args.run
    metadata = json.loads((directory / 'run.json').read_text())
    if metadata['status'] != 'trained' or metadata['actual_timesteps'] != metadata['requested_timesteps']:
        parser.error('Finish the experiment training budget first.')
    source = Path(metadata['initialization']['model'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == metadata['initialization']['sha256']
    output = directory / f'independent_{args.seed}_{args.episodes}'
    output.mkdir(exist_ok=False)
    models = {'before': source, 'sampled_final': ROOT / 'task_wrapper/models' / f'{args.run}.zip'}
    if args.control_model:
        models['fixed_continuation'] = args.control_model
    summaries = {}
    for label, path in models.items():
        model = CompatiblePolicy(PPO.load(path, device='cpu'))
        result = evaluate(model, metadata['environment'], output, episodes=args.episodes, seed=args.seed, prefix=label)
        summaries[label] = {'episodes': result['summary'], 'tasks': result['task_summary']}
        print(label + ': ' + json.dumps(summaries[label]), flush=True)
    (output / 'comparison.json').write_text(json.dumps(summaries, indent=2) + '\n')


if __name__ == '__main__':
    main()
