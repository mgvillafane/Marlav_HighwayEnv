"""Train the 4 cells x 5 seeds, test them on 200 fresh episodes, and write the table.

    python -B -m reward_2x2.run train --parallel 3
    python -B -m reward_2x2.run test --parallel 10
    python -B -m reward_2x2.run compare

Runs go to reward_2x2/results/<setup>_seed<seed>/ and reward_2x2/models/. A finished run is skipped; an unfinished one
is moved aside and started again (crosscheck.train cannot resume).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from reward_2x2.design import CELLS, FIRST_TEST_SEED, SEEDS, TEST_SET, TIMESTEPS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def finished(setup, seed):
    record = HERE / 'results' / f'{setup}_seed{seed}' / 'run.json'
    return record.exists() and json.loads(record.read_text(encoding='utf-8'))['status'] == 'trained'


def train_one(setup, seed):
    run = f'{setup}_seed{seed}'
    if finished(setup, seed):
        return run, 'skipped'
    directory = HERE / 'results' / run
    if directory.exists():
        directory.rename(directory.with_name(f'{run}_unfinished_{datetime.now():%Y%m%d_%H%M%S}'))
    (HERE / 'logs').mkdir(parents=True, exist_ok=True)
    with open(HERE / 'logs' / f'{run}.txt', 'w', encoding='utf-8') as log:
        code = subprocess.call([sys.executable, '-B', '-u', '-m', 'crosscheck.train', setup, '--seed', str(seed),
                                '--timesteps', str(TIMESTEPS), '--output', str(HERE)],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return run, f'exit {code}'


def test_one(setup, seed):
    run = f'{setup}_seed{seed}'
    output = HERE / 'test' / f'{run}.json'
    if output.exists() or not finished(setup, seed):
        return run, 'skipped'
    import torch
    from stable_baselines3 import PPO
    from crosscheck.environment import CrosscheckEnv
    from crosscheck.episodes import run_episodes, summarize
    from crosscheck.rllib_ppo import RLlibStylePPO
    from crosscheck.setups import SETUPS, environment_for
    torch.set_num_threads(1)
    algorithm = RLlibStylePPO if SETUPS[setup].get('ppo') == 'rllib' else PPO
    model = algorithm.load(HERE / 'models' / f'{run}.zip', device='cpu')
    env = CrosscheckEnv(**environment_for(setup))
    result = {'setup': setup, 'seed': seed, 'timesteps': model.num_timesteps, 'first_test_seed': FIRST_TEST_SEED}
    try:
        for mode in ('deterministic', 'sampled'):
            rows = run_episodes(env, model, TEST_SET, mode == 'deterministic')
            result[mode] = {**summarize(rows), 'rows': rows}
    finally:
        env.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    return run, f"success {result['deterministic']['success']}/{len(TEST_SET)}"


def compare():
    def rate(setup, seed, mode, key='success'):
        path = HERE / 'test' / f'{setup}_seed{seed}.json'
        return json.loads(path.read_text(encoding='utf-8'))[mode][key] / len(TEST_SET) if path.exists() else None

    table, lines = {}, []
    for mode in ('deterministic', 'sampled'):
        cells = {}
        for (reward, ppo), setup in CELLS.items():
            per_seed = [rate(setup, s, mode) for s in SEEDS]
            done = [v for v in per_seed if v is not None]
            cells[f'{reward}/{ppo}'] = {'setup': setup, 'per_seed': per_seed,
                                        'mean': float(np.mean(done)) if done else None,
                                        'crash': [rate(setup, s, mode, 'crash') for s in SEEDS],
                                        'timeout': [rate(setup, s, mode, 'timeout') for s in SEEDS]}

        def paired(a, b):  # a - b, paired by training seed
            pairs = [(x, y) for x, y in zip(cells[a]['per_seed'], cells[b]['per_seed']) if x is not None and y is not None]
            diffs = [x - y for x, y in pairs]
            return {'mean': float(np.mean(diffs)), 'min': min(diffs), 'max': max(diffs), 'seeds': len(diffs)} if diffs else None

        effects = {
            "Henry's reward minus Marcos's, under base PPO": paired('henry/base', 'marcos/base'),
            "Henry's reward minus Marcos's, under RLlib PPO": paired('henry/rllib', 'marcos/rllib'),
            "RLlib minus base PPO, with Marcos's reward": paired('marcos/rllib', 'marcos/base'),
            "RLlib minus base PPO, with Henry's reward": paired('henry/rllib', 'henry/base'),
        }
        table[mode] = {'cells': cells, 'effects': effects}
        lines += [f'### {mode.capitalize()} actions', '',
                  '| Reward \\ PPO | base PPO | RLlib PPO |', '|---|---|---|']
        for reward, label in (('marcos', "Marcos's"), ('henry', "Henry's")):
            row = []
            for ppo in ('base', 'rllib'):
                c = cells[f'{reward}/{ppo}']
                seeds = ', '.join('-' if v is None else f'{v:.0%}' for v in c['per_seed'])
                row.append('-' if c['mean'] is None else f"**{c['mean']:.0%}** ({seeds})")
            lines.append(f'| {label} | {row[0]} | {row[1]} |')
        lines += ['', '| One change | Success difference, mean [seed range] |', '|---|---|']
        for name, e in effects.items():
            lines.append(f'| {name} | ' + ('-' if e is None else
                         f"{e['mean']:+.0%} [{e['min']:+.0%}, {e['max']:+.0%}] ({e['seeds']} seeds)") + ' |')
        lines.append('')
    (HERE / 'results').mkdir(exist_ok=True)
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
    jobs = [(setup, seed) for seed in SEEDS for setup in CELLS.values()]  # seed-major: a partial grid stays balanced
    with ThreadPoolExecutor(args.parallel) as pool:
        work = [pool.submit(train_one if args.stage == 'train' else test_one, *job) for job in jobs]
        for future in work:
            print(*future.result(), flush=True)


if __name__ == '__main__':
    main()
