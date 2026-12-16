"""Henry's reward plus Marcos's timeout term (-0.5), on the multi-car task, under MDPPO, 4M decisions.

One change against `pr_henry_seed<s>` (reward_multicar): the timeout weight goes from 0 to 0.5, Marcos's value. Marcos's
reward (`pc_mdppo_seed<s>`) is shown as a reference, to see how much of the gap this closes. Same seeds, code, PPO
settings and test episodes as reward_multicar; the existing runs' tests are reused from there.

    python -B -m timeout_term.run train --parallel 5
    python -B -m timeout_term.run test --parallel 10
    python -B -m timeout_term.run compare
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ppo_parts.arms import CONFIRM_DECISIONS, CONFIRM_SEEDS, TEST_MAX_TASKS
from reward_multicar.run import HENRY, TESTS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / 'traffic_tasks/results'
HENRY_TIMEOUT = {**HENRY, 'timeout': 0.5}
NEW = 'pt_henry_timeout_seed{}'
ARMS = {  # name: (run pattern, folder holding its tests)
    'henry': ('pr_henry_seed{}', ROOT / 'reward_multicar' / 'test'),
    'henry_timeout': (NEW, HERE / 'test'),
    'marcos (reference)': ('pc_mdppo_seed{}', ROOT / 'reward_multicar' / 'test'),
}


def train_one(seed):
    name = NEW.format(seed)
    if (RUNS / name / 'final.zip').exists():
        return name, 'skipped'
    command = [sys.executable, '-B', '-u', '-m', 'traffic_tasks.train', '--run-name', name, '--seed', str(seed),
               '--timesteps', str(CONFIRM_DECISIONS), '--ppo', '{}', '--reward', json.dumps(HENRY_TIMEOUT),
               '--iv', 'timeout_term', '--control-run', f'pr_henry_seed{seed}']
    if (RUNS / name).exists():
        command.append('--resume')
    (HERE / 'logs').mkdir(parents=True, exist_ok=True)
    with open(HERE / 'logs' / f'{name}.txt', 'a', encoding='utf-8') as log:
        code = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return name, f'exit {code}'


def test_one(seed, test):
    first, last, scenario = TESTS[test]
    name = NEW.format(seed)
    output = HERE / 'test' / test / f'{name}.json'
    if output.exists() or not (RUNS / name / 'final.zip').exists():
        return name, test, 'skipped'
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-B', '-m', 'traffic_tasks.evaluate', str(RUNS / name / 'final.zip'),
               '--episodes', str(last - first), '--seed', str(first), '--max-tasks', str(TEST_MAX_TASKS),
               '--output', str(output)] + (['--scenario', json.dumps(scenario)] if scenario else [])
    return name, test, f'exit {subprocess.call(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)}'


def summary(path):
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding='utf-8'))
    return {'tasks_per_episode': float(np.mean([r['completed'] for r in result['rows']])),
            'crash_per_attempt': float(np.mean([a['collision'] for a in result['attempts']])),
            'timeout': result['summary']['timeout'], 'violations_per_episode': result['summary']['violations_per_episode']}


def compare():
    lines = []
    for test in TESTS:
        data = {arm: {s: summary(folder / test / f'{pattern.format(s)}.json') for s in CONFIRM_SEEDS}
                for arm, (pattern, folder) in ARMS.items()}
        seeds = [s for s in CONFIRM_SEEDS if all(data[arm][s] for arm in ARMS)]
        if not seeds:
            continue
        lines += [f'### Test `{test}` ({len(seeds)} seeds)', '',
                  '| Arm | Tasks per episode (of 10) | Per seed | Crash per attempted task | Timeout | Broken rules per episode |',
                  '|---|---|---|---|---|---|']
        for arm in ARMS:
            mean = {k: float(np.mean([data[arm][s][k] for s in seeds])) for k in data[arm][seeds[0]]}
            lines.append(f"| {arm} | {mean['tasks_per_episode']:.2f} | "
                         f"{[round(data[arm][s]['tasks_per_episode'], 2) for s in seeds]} | {mean['crash_per_attempt']:.1%} | "
                         f"{mean['timeout']:.1%} | {mean['violations_per_episode']:.2f} |")
        for other in ('henry', 'marcos (reference)'):
            d = [data['henry_timeout'][s]['tasks_per_episode'] - data[other][s]['tasks_per_episode'] for s in seeds]
            lines.append(f"\nhenry_timeout minus {other}, paired by seed: {np.mean(d):+.2f} tasks "
                         f"[{min(d):+.2f}, {max(d):+.2f}], per seed {[round(x, 2) for x in d]}")
        lines.append('')
    (HERE / 'table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('train', 'test', 'compare'))
    parser.add_argument('--parallel', type=int, default=5)
    args = parser.parse_args()
    if args.stage == 'compare':
        return compare()
    with ThreadPoolExecutor(args.parallel) as pool:
        work = ([pool.submit(train_one, s) for s in CONFIRM_SEEDS] if args.stage == 'train'
                else [pool.submit(test_one, s, t) for t in TESTS for s in CONFIRM_SEEDS])
        for future in work:
            print(*future.result(), flush=True)


if __name__ == '__main__':
    main()
