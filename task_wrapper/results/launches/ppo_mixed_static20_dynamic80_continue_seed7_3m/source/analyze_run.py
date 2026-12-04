"""Export last-run results, videos, and frozen-policy random-task evaluation."""
import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from task_wrapper.demo import ROOT, record
from task_wrapper.evaluate import evaluate
from task_wrapper.evaluate_task_experiment import CompatiblePolicy
from task_wrapper.experiment import make_sequence_env
from task_wrapper.task_distribution import sampling_configuration


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def csv_rows(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def record_random(policy, configuration, output, *, seed, expected, model_label):
    import imageio.v2 as imageio
    import imageio_ffmpeg
    from task_wrapper.rendering import RandomTaskViewer

    output.mkdir(parents=True, exist_ok=True)
    env = make_sequence_env(configuration, render_mode='rgb_array')
    fps = configuration['env_config']['policy_frequency']
    trace, total, frames_written = [], 0.0, 0
    try:
        obs, initial = env.reset(seed=seed)
        road, ego, anchor = env.base.highway.road, env.base.highway.vehicle, env.base.anchor
        env.base.highway.viewer = RandomTaskViewer(env.base.highway, env.base, env, seed=seed, model_label=model_label)
        frame = env.render()
        imageio.imwrite(output / 'start.png', frame)
        with imageio.get_writer(str(output / 'random_tasks.mp4'), fps=fps, codec='libx264', macro_block_size=1,
                                output_params=['-movflags', '+faststart']) as writer:
            writer.append_data(frame)
            frames_written += 1
            done = False
            while not done:
                task_before = env.current_task.slot
                action = int(policy.predict(obs, deterministic=True)[0])
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total += reward
                assert env.base.highway.road is road and env.base.highway.vehicle is ego and env.base.anchor is anchor
                assert abs(reward - sum(info['reward_components'].values())) < 1e-6
                trace.append({'time': float(env.base.highway.time), 'task': task_before, 'action': action,
                              'reward': reward, 'task_completed': info['task_completed'],
                              'completed_tasks': info['completed_tasks'], 'remaining_seconds': info['task_time_remaining'],
                              'ego_position': ego.position.tolist(), 'anchor_position': anchor.position.tolist()})
                frame = env.render()
                writer.append_data(frame)
                frames_written += 1
                if info['task_completed']:
                    imageio.imwrite(output / f'task_{info["completed_tasks"]}.png', frame)
            imageio.imwrite(output / 'final.png', frame)
            for _ in range(2 * fps):
                writer.append_data(frame)
                frames_written += 1
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(output / 'random_tasks.mp4'))
        assert frames == frames_written == len(trace) + 1 + 2 * fps
        assert abs(total - sum(info['episode_reward_components'].values())) < 1e-6
        assert int(info['is_success']) == int(expected['success'])
        assert info['completed_tasks'] == int(expected['completed_tasks'])
        assert abs(info['elapsed_time'] - float(expected['elapsed_seconds'])) < 1e-6
        episode = {'seed': seed, 'controller': 'Frozen final PPO; deterministic actions; no scripted driving or retraining',
                   'configuration': configuration, 'success': info['is_success'], 'collision': info['is_collision'],
                   'timeout': info['is_timeout'], 'route_violation': info.get('is_route_violation', False),
                   'completed_tasks': info['completed_tasks'], 'sampled_tasks': info['sampled_tasks'],
                   'events': info['task_history'], 'elapsed_seconds': info['elapsed_time'], 'reward': total,
                   'video_frames': frames, 'video_seconds': seconds, 'continuous_episode_verified': True,
                   'evaluation_replay_matches': True, 'trace': trace}
        write_json(output / 'episode.json', episode)
        return episode
    finally:
        env.close()


def evaluation_cached(policy, configuration, output, *, prefix, seed, episodes):
    saved = output / f'{prefix}.json'
    if saved.exists():
        result = json.loads(saved.read_text())
        assert result['first_seed'] == seed and result['episodes'] == episodes
        print(f'Reusing completed {prefix} evaluation.', flush=True)
        return result
    return evaluate(policy, configuration, output, prefix=prefix, seed=seed, episodes=episodes, progress_every=100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='ppo_pass_simple_continue_seed7_2m')
    parser.add_argument('--episodes', type=int, default=600)
    parser.add_argument('--output-name', default='analysis_20261130')
    args = parser.parse_args()
    if args.episodes < 2 or args.episodes % 2:
        parser.error('Use an even number of episodes, at least two.')
    if any(Path(name).name != name or name in ('.', '..') for name in (args.run, args.output_name)):
        parser.error('Run and output-name must be single directory names.')
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    torch.set_num_threads(1)
    directory = ROOT / 'task_wrapper/results' / args.run
    metadata = json.loads((directory / 'run.json').read_text())
    if metadata['status'] != 'trained' or metadata['actual_timesteps'] != metadata['requested_timesteps']:
        parser.error('The full training run must be finished.')
    model_path = ROOT / 'task_wrapper/models' / f'{args.run}.zip'
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    settings_path = ROOT / 'task_wrapper/sampled_tasks.json'
    fixed_config = deepcopy(metadata['environment'])
    random_config = deepcopy(fixed_config)
    random_config['goal_config']['task_distribution'] = json.loads(settings_path.read_text())
    random_config = sampling_configuration(random_config)
    output = directory / args.output_name
    output.mkdir(exist_ok=True)
    identity = {'run': args.run, 'model_sha256': model_sha, 'episodes_per_protocol': args.episodes,
                'fixed_seed': 20000, 'random_seed': 30000, 'fixed_configuration': fixed_config,
                'random_configuration': random_config}
    manifest_path = output / 'analysis.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing['identity'] != identity:
            parser.error('Existing analysis uses different inputs; choose a new output-name.')
    manifest = {'identity': identity, 'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
                'policy_adapter': 'Filter extra random-task observation keys to the saved policy input space. '
                                  'Current-goal semantic context is supplied by the sampler; policy weights are frozen.',
                'settings_sha256': hashlib.sha256(settings_path.read_bytes()).hexdigest()}
    write_json(manifest_path, manifest)
    write_json(output / 'fixed_configuration.json', fixed_config)
    write_json(output / 'random_configuration.json', random_config)
    print(f'Analyzing final checkpoint: {metadata["total_lifetime_timesteps"]:,} lifetime steps; SHA256 {model_sha}', flush=True)
    video_records = []
    for side in ('left', 'right'):
        folder = output / 'videos' / f'fixed_{side}'
        if (folder / 'episode.json').exists():
            episode = json.loads((folder / 'episode.json').read_text())
        else:
            print(f'Recording fixed {side.upper()} replay...', flush=True)
            episode = record(model_path, folder, side=side, seed=7)
        video_records.append({'name': f'Fixed {side.upper()}', 'path': str(folder / 'sequence.mp4'),
                              'seed': 7, 'selection': 'Declared fixed demonstration, target speed 15 m/s, centered starting lanes',
                              'success': episode['sequence_success'], 'completed_tasks': episode['completed_tasks'],
                              'task_count': 4, 'seconds': episode['elapsed_seconds'], 'thumbnail': str(folder / 'final.png')})
    write_json(output / 'videos.json', video_records)
    from task_wrapper.analysis_report import build_report
    if not (output / 'training_report.pdf').exists():
        build_report(directory, output, pdf_name='training_report.pdf')
    print(f'Training PDF ready: {output / "training_report.pdf"}', flush=True)
    model = PPO.load(model_path, device='cpu')
    policy = CompatiblePolicy(model)
    print('Independent fixed-sequence evaluation: 600 cases starting at seed 20000.' if args.episodes == 600
          else f'Independent fixed-sequence evaluation: {args.episodes} cases.', flush=True)
    fixed = evaluation_cached(policy, fixed_config, output, prefix='fixed_independent', seed=20000, episodes=args.episodes)
    print('Random-draw evaluation: six uniform online draws, 20 seconds per task; no further training.', flush=True)
    random_result = evaluation_cached(policy, random_config, output, prefix='random_draws', seed=30000, episodes=args.episodes)
    rows = csv_rows(output / 'random_draws_episodes.csv')
    selected = [('random_first', rows[0], 'First predeclared evaluation episode')]
    ranked = sorted(rows, key=lambda row: (-int(row['completed_tasks']), -int(row['success']), int(row['seed'])))
    best = next(row for row in ranked if row['seed'] != rows[0]['seed'])
    selected.append(('random_most_completed', best, 'Highest completed-task count among remaining episodes; smallest seed breaks ties'))
    if all(int(row['success']) for _, row, _ in selected):
        failure = next((row for row in rows if not int(row['success'])), None)
        if failure:
            selected.append(('random_failure', failure, 'First unsuccessful evaluation episode'))
    for name, expected, selection in selected:
        folder = output / 'videos' / name
        seed = int(expected['seed'])
        print(f'Recording {name}, seed {seed}: {expected["completed_tasks"]}/6 tasks...', flush=True)
        if (folder / 'episode.json').exists():
            episode = json.loads((folder / 'episode.json').read_text())
        else:
            episode = record_random(policy, random_config, folder, seed=seed, expected=expected,
                                    model_label=f'Final PPO ({metadata["total_lifetime_timesteps"] / 1e6:g}M lifetime steps)')
        video_records.append({'name': name.replace('_', ' ').title(), 'path': str(folder / 'random_tasks.mp4'),
                              'seed': seed, 'selection': selection, 'success': episode['success'],
                              'completed_tasks': episode['completed_tasks'], 'task_count': 6,
                              'seconds': episode['elapsed_seconds'], 'thumbnail': str(folder / 'final.png')})
    write_json(output / 'videos.json', video_records)
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == model_sha
    manifest.update(status='evaluated',
                    checkpoint_unchanged_verified=True, fixed_summary=fixed['summary'],
                    random_summary=random_result['summary'], random_task_summary=random_result['task_summary'],
                    videos=video_records)
    write_json(manifest_path, manifest)
    build_report(directory, output)
    manifest.update(status='complete', finished_utc=datetime.now(timezone.utc).isoformat(),
                    report_sha256=hashlib.sha256((output / 'results_report.pdf').read_bytes()).hexdigest())
    write_json(manifest_path, manifest)
    print(json.dumps({'report': str(output / 'results_report.pdf'), 'fixed': fixed['summary']['overall'],
                      'random_draws': random_result['summary']['overall'],
                      'random_tasks': random_result['task_summary'], 'videos': len(video_records)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
