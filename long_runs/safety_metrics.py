"""Post-hoc safety and efficiency metrics, Henry's vs Marcos's reward, from the saved tests (not pre-registered).

    python -B -m long_runs.safety_metrics
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1007, 1107, 1207, 1307, 1407)
# Sampled: the same 10M models and test episodes with actions sampled from the policy, as in training
# (`evaluate.py --sampled`), instead of always the most likely action.
PAIRS = {'10M sampled': ('long_runs/test_sampled/{t}/pl_henry_seed{s}.json', 'long_runs/test_sampled/{t}/pl_marcos_seed{s}.json'),
         '10M': ('long_runs/test/{t}/pl_henry_seed{s}.json', 'long_runs/test/{t}/pl_marcos_seed{s}.json'),
         '4M': ('reward_multicar/test/{t}/pr_henry_seed{s}.json', 'reward_multicar/test/{t}/pc_mdppo_seed{s}.json')}
LOWER_IS_BETTER = {'crash_per_task', 'timeout_per_task', 'crash_per_minute'}


def load(pattern, test, seed):
    return json.loads((ROOT / pattern.format(t=test, s=seed)).read_text(encoding='utf-8'))


def metrics(result):
    attempts, rows = result['attempts'], result['rows']
    n, done = len(attempts), sum(a['done'] for a in attempts)
    crashes, timeouts = sum(a['collision'] for a in attempts), sum(r['timeout'] for r in rows)
    return {'tasks_per_episode': np.mean([r['completed'] for r in rows]), 'success_per_task': done / n,
            'crash_per_task': crashes / n, 'timeout_per_task': timeouts / n,
            'success_minus_crash_per_task': (done - crashes) / n, 'tasks_per_crash': done / max(crashes, 1),
            'crash_per_minute': crashes / sum(r['seconds'] for r in rows) * 60}


def same_task_outcomes(test='main'):
    """For each of Henry's 10M timeouts: what Marcos's model did on the identical task (same episode, index, car)."""
    count = Counter()
    for seed in SEEDS:
        henry, marcos = (load(p, test, seed) for p in PAIRS['10M'])
        other = {(a['seed'], a['task_index']): a for a in marcos['attempts']}
        last = {a['seed']: a for a in henry['attempts']}
        for row in henry['rows']:
            if not row['timeout']:
                continue
            mine, theirs = last[row['seed']], other.get((row['seed'], last[row['seed']]['task_index']))
            if theirs is None or (theirs['slot'], theirs['car_id']) != (mine['slot'], mine['car_id']):
                count['different task'] += 1
            else:
                count['done' if theirs['done'] else 'crash' if theirs['collision'] else 'timeout'] += 1
    return dict(count)


def main():
    lines = []
    for budget, (henry, marcos) in PAIRS.items():
        for test in ('main', 'dense'):
            if not (ROOT / henry.format(t=test, s=SEEDS[0])).exists():
                continue
            h = [metrics(load(henry, test, s)) for s in SEEDS]
            m = [metrics(load(marcos, test, s)) for s in SEEDS]
            lines += [f'### {budget}, test `{test}`', '', '| Metric | Henry | Marcos | Henry better on | Henry minus Marcos per seed |', '|---|---|---|---|---|']
            for key in h[0]:
                diff = np.array([x[key] for x in h]) - np.array([x[key] for x in m])
                better = int(sum(diff < 0 if key in LOWER_IS_BETTER else diff > 0))
                lines.append(f"| {key} | {np.mean([x[key] for x in h]):.3f} | {np.mean([x[key] for x in m]):.3f} | {better}/5 seeds | {[round(float(x), 3) for x in diff]} |")
            lines.append('')
    lines.append(f"Henry's 10M timeouts, what Marcos's model did on the identical task (main): {same_task_outcomes()}")
    (Path(__file__).with_name('safety_metrics.md')).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
