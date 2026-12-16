"""Round 3 learning curves: tasks per episode on the periodic check episodes during training (not the final test)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parents[1] / 'traffic_tasks' / 'results'
SEEDS = (1007, 1107, 1207, 1307, 1407)
STEPS = list(range(500_000, 10_000_001, 500_000))
ARMS = [('Marcos reward', 'pl_marcos_seed{}', '#257de0', '-'),
        ('Henry reward', 'pl_henry_seed{}', '#f47230', '-'),
        ('Henry reward + curriculum (switch at 5M)', 'pl_henry_cur_seed{}', '#7a5cc4', '--'),
        ('Marcos reward, no hints', 'ph_no_hints_seed{}', '#2a9d6f', '-.')]


def curve(pattern):
    return np.array([[json.loads((RUNS / pattern.format(s) / f'monitoring_{t}.json').read_text())['summary']
                      ['tasks_per_episode'] for t in STEPS] for s in SEEDS])


if __name__ == '__main__':
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.array(STEPS) / 1e6
    for label, pattern, color, style in ARMS:
        mean = curve(pattern).mean(axis=0)
        ax.plot(x, mean, color=color, linestyle=style, linewidth=2, label=f'{label} ({mean[-1]:.2f} at 10M)')
    ax.axvline(4, color='#999', linewidth=1)
    ax.text(4.1, 0.6, 'continued from 4M', color='#666', fontsize=9)
    ax.axvline(5, color='#7a5cc4', linewidth=1, alpha=0.4)
    ax.set(xlabel='Training decisions (millions)', ylabel='Tasks per episode (of 10), check episodes',
           ylim=(0, 8), xlim=(0.5, 10), title='Round 3 learning curves, mean of 5 seeds')
    ax.grid(axis='y', color='#e5e5e5'); ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    fig.tight_layout(); fig.savefig(Path(__file__).with_name('training_curves.png'), dpi=150)
