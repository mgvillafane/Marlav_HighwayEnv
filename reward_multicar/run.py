"""Henry's reward vs the traffic_tasks reward (Marcos's design, scaled to +-1) on the multi-car task, under MDPPO.

One change: the reward. The control arm is the confirmation round's `pc_mdppo_seed<s>` (same code, seeds, 4M
decisions, MDPPO); this script trains only `pr_henry_seed<s>`. Both are tested here the same way.

    python -B -m reward_multicar.run train --parallel 3
    python -B -m reward_multicar.run test --parallel 10
    python -B -m reward_multicar.run compare
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ppo_parts.arms import CONFIRM_DECISIONS, CONFIRM_SEEDS, CONFIRM_TEST_SEEDS, TEST_MAX_TASKS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / 'traffic_tasks/results'
# Henry's reward (Track B `ours`, crosscheck HENRY_REWARD): +1 finished task, -1 crash, -0.004 per decision, nothing
# else. Kept exactly as he used it, including its flaw (a timeout can cost more than an early crash), so the only
# change against the control is "which reward".
HENRY = {'done': 1.0, 'crash': 1.0, 'time': 0.004, 'timeout': 0.0, 'violation': 0.0, 'in_goal': 0.0, 'progress': 0.0,
         'risk': 0.0}
ARMS = {'marcos': 'pc_mdppo_seed{}', 'henry': 'pr_henry_seed{}'}
TESTS = {  # name: (first seed, last seed, scenario change)
    'main': (*CONFIRM_TEST_SEEDS, None),            # 3-8 cars, as trained; the confirmation round's test episodes
    'dense': (152_000, 152_300, {'cars': [8, 8]}),  # 8 cars, the hardest end of the 3-8 training range; unused seeds (checked 2026-12-14)
}


def train_one(seed):
    name = ARMS['henry'].format(seed)
    if (RUNS / name / 'final.zip').exists():
        return name, 'skipped'
    command = [sys.executable, '-B', '-u', '-m', 'traffic_tasks.train', '--run-name', name, '--seed', str(seed),
               '--timesteps', str(CONFIRM_DECISIONS), '--ppo', '{}', '--reward', json.dumps(HENRY),
               '--iv', 'reward', '--control-run', ARMS['marcos'].format(seed)]
    if (RUNS / name).exists():
        command.append('--resume')
    (HERE / 'logs').mkdir(parents=True, exist_ok=True)
    with open(HERE / 'logs' / f'{name}.txt', 'a', encoding='utf-8') as log:
        code = subprocess.call(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return name, f'exit {code}'


def test_one(name, test):
    first, last, scenario = TESTS[test]
    output = HERE / 'test' / test / f'{name}.json'
    if output.exists() or not (RUNS / name / 'final.zip').exists():
        return name, test, 'skipped'
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-B', '-m', 'traffic_tasks.evaluate', str(RUNS / name / 'final.zip'),
               '--episodes', str(last - first), '--seed', str(first), '--max-tasks', str(TEST_MAX_TASKS),
               '--output', str(output)] + (['--scenario', json.dumps(scenario)] if scenario else [])
    code = subprocess.call(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return name, test, f'exit {code}'


def summary(name, test):
    path = HERE / 'test' / test / f'{name}.json'
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding='utf-8'))
    s = result['summary']
    return {'tasks_per_episode': float(np.mean([r['completed'] for r in result['rows']])),
            'crash_per_attempt': float(np.mean([a['collision'] for a in result['attempts']])),
            'timeout': s['timeout'], 'violations_per_episode': s['violations_per_episode']}


def compare():
    table, lines = {}, []
    for test in TESTS:
        arms = {arm: {seed: summary(pattern.format(seed), test) for seed in CONFIRM_SEEDS} for arm, pattern in ARMS.items()}
        both = [s for s in CONFIRM_SEEDS if arms['marcos'][s] and arms['henry'][s]]
        if not both:
            continue
        row = {arm: {key: float(np.mean([v[s][key] for s in both])) for key in v[both[0]]} for arm, v in arms.items()}
        diffs = [arms['henry'][s]['tasks_per_episode'] - arms['marcos'][s]['tasks_per_episode'] for s in both]
        table[test] = {'seeds': both, 'arms': row,
                       'per_seed': {arm: [round(v[s]['tasks_per_episode'], 2) for s in both] for arm, v in arms.items()},
                       'henry_minus_marcos': {'mean': float(np.mean(diffs)), 'min': min(diffs), 'max': max(diffs)}}
        lines += [f'### Test `{test}` ({TESTS[test][2] or "3-8 cars, as trained"}; {len(both)} seeds)', '',
                  '| Reward | Tasks per episode (of 10) | Per seed | Crash per attempted task | Timeout | Broken rules per episode |',
                  '|---|---|---|---|---|---|']
        for arm in ARMS:
            r = row[arm]
            lines.append(f"| {arm} | {r['tasks_per_episode']:.2f} | {table[test]['per_seed'][arm]} | "
                         f"{r['crash_per_attempt']:.1%} | {r['timeout']:.1%} | {r['violations_per_episode']:.2f} |")
        d = table[test]['henry_minus_marcos']
        lines += ['', f"Henry minus Marcos, paired by seed: {d['mean']:+.2f} tasks [{d['min']:+.2f}, {d['max']:+.2f}]", '']
    (HERE / 'table.json').write_text(json.dumps(table, indent=1) + '\n', encoding='utf-8')
    (HERE / 'table.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('train', 'test', 'compare'))
    parser.add_argument('--parallel', type=int, default=3)
    args = parser.parse_args()
    if args.stage == 'compare':
        return compare()
    with ThreadPoolExecutor(args.parallel) as pool:
        if args.stage == 'train':
            work = [pool.submit(train_one, seed) for seed in CONFIRM_SEEDS]
        else:
            work = [pool.submit(test_one, pattern.format(seed), test)
                    for test in TESTS for seed in CONFIRM_SEEDS for pattern in ARMS.values()]
        for future in work:
            print(*future.result(), flush=True)


if __name__ == '__main__':
    main()
