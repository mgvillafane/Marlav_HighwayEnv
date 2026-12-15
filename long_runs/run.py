"""Round 3: longer training (10M) for both rewards, Henry's reward with vs without a success-first curriculum, and
MDPPO with vs without the 6 hand-made hint inputs (10M, and its 4M checkpoint). Each comparison changes one thing; see NOTES.md.

    python -B -m long_runs.run train --parallel 6
    python -B -m long_runs.run test --parallel 12
    python -B -m long_runs.run compare

The 10M runs of both rewards continue the 4M runs of the reward test (copied, so those stay as they were). The
curriculum runs stop at 4M and resume the same way, so every 10M run has the same break.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from ppo_parts.arms import CONFIRM_SEEDS, TEST_MAX_TASKS
from reward_multicar.run import HENRY, TESTS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / 'traffic_tasks/results'
SUCCESS_ONLY = dict.fromkeys(HENRY, 0.0) | {'done': 1.0}  # Track B's first stage: +1 per finished task, nothing else.
LONG, BREAK, SWITCH = 10_000_000, 4_000_000, 5_000_000
NO_HINTS = {'hide_hints': True}  # navigation inputs 7-12 set to zero
ARMS = {
    'marcos_10m': {'name': 'pl_marcos_seed{}', 'source': 'pc_mdppo_seed{}', 'reward': None},
    'henry_10m': {'name': 'pl_henry_seed{}', 'source': 'pr_henry_seed{}', 'reward': HENRY},
    'henry_curriculum_10m': {'name': 'pl_henry_cur_seed{}', 'reward': SUCCESS_ONLY, 'reward_after': HENRY,
                             'switch_at': SWITCH},
    'no_hints_10m': {'name': 'ph_no_hints_seed{}', 'reward': None, 'scenario': NO_HINTS},
}
# 4M MDPPO control for the hints test: already tested by reward_multicar/ on the same test episodes.
CONTROL_4M = ('pc_mdppo_seed{}', ROOT / 'reward_multicar/test')
COMPARISONS = {  # name: (arm, control arm, what changes)
    'reward_at_10m': ('henry_10m', 'marcos_10m', "Henry's reward instead of Marcos's"),
    'curriculum': ('henry_curriculum_10m', 'henry_10m', 'success-only reward for the first 5M decisions'),
    'hints_at_10m': ('no_hints_10m', 'marcos_10m', 'the 6 hand-made hint inputs set to zero'),
    'hints_at_4m': ('no_hints_10m@4m', 'control_4m', 'the 6 hand-made hint inputs set to zero (4M checkpoint)'),
}


def command(arm, seed, timesteps, resume):
    spec, name = ARMS[arm], ARMS[arm]['name'].format(seed)
    line = [sys.executable, '-B', '-u', '-m', 'traffic_tasks.train', '--run-name', name, '--seed', str(seed),
            '--timesteps', str(timesteps), '--ppo', '{}', '--iv', arm]
    for flag, key in (('--reward', 'reward'), ('--scenario', 'scenario'), ('--reward-after', 'reward_after')):
        if spec.get(key) is not None:
            line += [flag, json.dumps(spec[key])]
    if spec.get('switch_at') is not None:
        line += ['--switch-at', str(spec['switch_at'])]
    return line + (['--resume'] if resume else [])


def call(name, line):
    (HERE / 'logs').mkdir(parents=True, exist_ok=True)
    with open(HERE / 'logs' / f'{name}.txt', 'a', encoding='utf-8') as log:
        log.write(' '.join(line) + '\n'); log.flush()
        return subprocess.call(line, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def reached(name, timesteps):
    return (RUNS / name / f'checkpoint_{timesteps}.zip').exists() and (RUNS / name / 'final.zip').exists()


def train_one(arm, seed):
    spec, name = ARMS[arm], ARMS[arm]['name'].format(seed)
    target = spec.get('timesteps', LONG)
    if reached(name, target):
        return name, 'skipped'
    if spec.get('source') and not (RUNS / name).exists():
        source = RUNS / spec['source'].format(seed)
        assert (source / f'checkpoint_{BREAK}.zip').exists(), source
        shutil.copytree(source, RUNS / name, ignore=shutil.ignore_patterns('final.zip'))
    steps = [target] if target == BREAK else [BREAK, target]
    for timesteps in steps:
        if reached(name, timesteps):
            continue
        code = call(name, command(arm, seed, timesteps, resume=(RUNS / name).exists()))
        if code:
            return name, f'exit {code} at {timesteps:,}'
    return name, 'exit 0'


def test_one(arm, seed, test, model='final'):
    first, last, scenario = TESTS[test]
    spec, name = ARMS[arm], ARMS[arm]['name'].format(seed)
    output = HERE / 'test' / test / f"{name}{'' if model == 'final' else '@4m'}.json"
    if output.exists() or not reached(name, spec.get('timesteps', LONG)):
        return name, test, 'skipped'
    scenario = {**(scenario or {}), **(spec.get('scenario') or {})}  # A model without hints is tested without them.
    output.parent.mkdir(parents=True, exist_ok=True)
    line = [sys.executable, '-B', '-m', 'traffic_tasks.evaluate', str(RUNS / name / f'{model}.zip'),
            '--episodes', str(last - first), '--seed', str(first), '--max-tasks', str(TEST_MAX_TASKS),
            '--output', str(output)] + (['--scenario', json.dumps(scenario)] if scenario else [])
    return name, test, f'exit {subprocess.call(line, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)}'


def summary(path):
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding='utf-8'))
    return {'tasks_per_episode': float(np.mean([r['completed'] for r in result['rows']])),
            'crash_per_attempt': float(np.mean([a['collision'] for a in result['attempts']])),
            'timeout': result['summary']['timeout'], 'violations_per_episode': result['summary']['violations_per_episode']}


def results(arm, test):
    if arm == 'control_4m':
        pattern, folder = CONTROL_4M
        return {s: summary(folder / test / f'{pattern.format(s)}.json') for s in CONFIRM_SEEDS}
    arm, _, at = arm.partition('@')
    return {s: summary(HERE / 'test' / test / f"{ARMS[arm]['name'].format(s)}{'@' + at if at else ''}.json")
            for s in CONFIRM_SEEDS}


def compare():
    table, lines = {}, []
    for comparison, (arm, control, change) in COMPARISONS.items():
        for test in TESTS:
            a, c = results(arm, test), results(control, test)
            seeds = [s for s in CONFIRM_SEEDS if a[s] and c[s]]
            if not seeds:
                continue
            diffs = [a[s]['tasks_per_episode'] - c[s]['tasks_per_episode'] for s in seeds]
            row = {name: {key: float(np.mean([v[s][key] for s in seeds])) for key in v[seeds[0]]}
                   for name, v in ((arm, a), (control, c))}
            table.setdefault(comparison, {})[test] = {
                'seeds': seeds, 'arms': row, 'per_seed_difference': [round(d, 2) for d in diffs],
                'difference': {'mean': float(np.mean(diffs)), 'min': min(diffs), 'max': max(diffs)}}
            lines += [f'### {comparison}: {change} (test `{test}`, {len(seeds)} seeds)', '',
                      '| Arm | Tasks per episode (of 10) | Crash per attempted task | Timeout | Broken rules per episode |',
                      '|---|---|---|---|---|']
            for name in (control, arm):
                r = row[name]
                lines.append(f"| {name} | {r['tasks_per_episode']:.2f} | {r['crash_per_attempt']:.1%} | "
                             f"{r['timeout']:.1%} | {r['violations_per_episode']:.2f} |")
            d = table[comparison][test]['difference']
            lines += ['', f"{arm} minus {control}, paired by seed: {d['mean']:+.2f} tasks "
                      f"[{d['min']:+.2f}, {d['max']:+.2f}], per seed {table[comparison][test]['per_seed_difference']}", '']
    (HERE / 'table.json').write_text(json.dumps(table, indent=1) + '\n', encoding='utf-8')
    (HERE / 'table.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('train', 'test', 'compare'))
    parser.add_argument('--parallel', type=int, default=6)
    args = parser.parse_args()
    if args.stage == 'compare':
        return compare()
    # Longest first (curriculum and no-hints train from zero to 10M), then the resumed runs.
    order = ('henry_curriculum_10m', 'no_hints_10m', 'marcos_10m', 'henry_10m')
    with ThreadPoolExecutor(args.parallel) as pool:
        if args.stage == 'train':
            work = [pool.submit(train_one, arm, seed) for arm in order for seed in CONFIRM_SEEDS]
        else:
            work = [pool.submit(test_one, arm, seed, test) for test in TESTS for arm in order for seed in CONFIRM_SEEDS]
            work += [pool.submit(test_one, 'no_hints_10m', seed, test, f'checkpoint_{BREAK}')
                     for test in TESTS for seed in CONFIRM_SEEDS]
        for future in work:
            print(*future.result(), flush=True)


if __name__ == '__main__':
    main()
