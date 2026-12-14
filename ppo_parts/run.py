"""Train every arm and seed, a few runs at a time, then test each final model:

    python -B -m ppo_parts.run train --parallel 6
    python -B -m ppo_parts.run test --parallel 12
    python -B -m ppo_parts.run compare

Runs go to traffic_tasks/results/pp_<arm>_seed<seed>/. A finished run (final.zip) is skipped, so the same command
continues after a stop. Test results go to ppo_parts/results/test/<run>.json.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ppo_parts.arms import ARMS, PARTS, ROUNDS, TEST_MAX_TASKS, run_name

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / 'traffic_tasks/results'
RESULTS = Path(__file__).with_name('results')
ROUND = ROUNDS['screen']  # set in main()


def train_one(arm, seed):
    name = run_name(arm, seed, ROUND['prefix'])
    if (RUNS / name / 'final.zip').exists():
        return name, 'skipped'
    resume = (RUNS / name).exists()
    command = [sys.executable, '-B', '-u', '-m', 'traffic_tasks.train', '--run-name', name, '--seed', str(seed),
               '--timesteps', str(ROUND['decisions']), '--ppo', json.dumps(ARMS[arm]),
               '--iv', 'mdppo' if arm == 'mdppo' else arm, '--control-run', run_name('mdppo', seed, ROUND['prefix'])]
    if resume:
        command.append('--resume')
    (RESULTS / 'logs').mkdir(parents=True, exist_ok=True)
    with open(RESULTS / 'logs' / f'{name}.txt', 'a', encoding='utf-8') as log:
        code = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return name, f'exit {code}'


def test_one(name):
    output = RESULTS / 'test' / f'{name}.json'
    if output.exists() or not (RUNS / name / 'final.zip').exists():
        return name, 'skipped'
    output.parent.mkdir(parents=True, exist_ok=True)
    first, last = ROUND['test_seeds']
    command = [sys.executable, '-B', '-m', 'traffic_tasks.evaluate', str(RUNS / name / 'final.zip'),
               '--episodes', str(last - first), '--seed', str(first), '--max-tasks', str(TEST_MAX_TASKS),
               '--output', str(output)]
    code = subprocess.call(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return name, f'exit {code}'


def compare():
    """Per arm: mean over seeds, and the difference to mdppo paired by seed (mean and range over seeds)."""
    def summary(name):
        path = RESULTS / 'test' / f'{name}.json'
        if not path.exists():
            return None
        result = json.loads(path.read_text(encoding='utf-8'))
        rows = result['rows']
        attempts = result['attempts']
        return {'tasks_per_episode': float(np.mean([r['completed'] for r in rows])),
                'tasks_done': result['summary']['tasks_done'],
                'crash_per_attempt': float(np.mean([a['collision'] for a in attempts])),
                'timeout': result['summary']['timeout']}

    table = {}
    seeds, prefix = ROUND['seeds'], ROUND['prefix']
    for arm in ROUND['arms']:
        values = {seed: summary(run_name(arm, seed, prefix)) for seed in seeds}
        base = {seed: summary(run_name('mdppo', seed, prefix)) for seed in seeds}
        done = [seed for seed in seeds if values[seed] and base[seed]]
        if not done:
            continue
        row = {key: float(np.mean([values[s][key] for s in done])) for key in values[done[0]]}
        diffs = [values[s]['tasks_per_episode'] - base[s]['tasks_per_episode'] for s in done]
        row.update(seeds=len(done), per_seed=[round(values[s]['tasks_per_episode'], 2) for s in done],
                   minus_mdppo=float(np.mean(diffs)), minus_mdppo_range=[float(min(diffs)), float(max(diffs))])
        table[arm] = row
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{ROUND['table']}.json").write_text(json.dumps(table, indent=1) + '\n', encoding='utf-8')
    lines = ['| Arm | Set back to conservative | Tasks per episode (of 10) | Per seed | Minus mdppo (seed range) '
             '| Crash per attempted task | Timeout |', '|---|---|---|---|---|---|---|']
    for arm, row in sorted(table.items(), key=lambda item: -item[1]['tasks_per_episode']):
        part = arm[3:] if arm.startswith('no_') else None
        what = ('KL penalty 0.2 -> 0 (no early stop)' if arm == 'no_kl_penalty' else
                f"{PARTS[part][0]}: {PARTS[part][1]} -> {ARMS[arm]}" if part else
                'nothing' if arm == 'mdppo' else 'all twelve')
        lines.append(f"| `{arm}` | {what} | {row['tasks_per_episode']:.2f} | {row['per_seed']} | "
                     f"{row['minus_mdppo']:+.2f} [{row['minus_mdppo_range'][0]:+.2f}, {row['minus_mdppo_range'][1]:+.2f}] | "
                     f"{row['crash_per_attempt']:.1%} | {row['timeout']:.1%} |")
    (RESULTS / f"{ROUND['table']}.md").write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('train', 'test', 'compare'))
    parser.add_argument('--parallel', type=int, default=6)
    parser.add_argument('--round', choices=tuple(ROUNDS), default='screen')
    parser.add_argument('--arms', nargs='*')
    args = parser.parse_args()
    global ROUND, RESULTS
    ROUND = ROUNDS[args.round]
    RESULTS = Path(__file__).with_name(ROUND['results'])
    arms = args.arms or list(ROUND['arms'])
    if args.stage == 'compare':
        compare()
        return
    # Seed-major order: every arm's first seed finishes before any second seed, so a partial screen is balanced.
    jobs = [(arm, seed) for seed in ROUND['seeds'] for arm in arms]
    with ThreadPoolExecutor(args.parallel) as pool:
        work = (pool.submit(train_one, *job) for job in jobs) if args.stage == 'train' else \
               (pool.submit(test_one, run_name(*job, ROUND['prefix'])) for job in jobs)
        for future in list(work):
            print(*future.result(), flush=True)


if __name__ == '__main__':
    main()
