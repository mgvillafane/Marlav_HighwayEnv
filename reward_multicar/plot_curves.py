"""Training curves of the 4M reward test: tasks per episode in the periodic checks (50 episodes, every 0.5M decisions).

    python -B -m reward_multicar.plot_curves
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ppo_parts.arms import CONFIRM_SEEDS

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'traffic_tasks/results'
ARMS = (("Marcos's reward", 'pc_mdppo_seed{}', '#257de0'), ("Henry's reward", 'pr_henry_seed{}', '#f47230'))
STEPS = [500_000 * k for k in range(1, 9)]


def curve(name):
    return [json.loads((RUNS / name / f'monitoring_{s}.json').read_text())['summary']['tasks_per_episode'] for s in STEPS]


def main():
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    x = np.array(STEPS) / 1e6
    for label, pattern, color in ARMS:
        runs = np.array([curve(pattern.format(seed)) for seed in CONFIRM_SEEDS])
        for run in runs:
            ax.plot(x, run, color=color, lw=1, alpha=0.3)
        mean = runs.mean(0)
        ax.plot(x, mean, color=color, lw=2.5, marker='o', ms=5,
                label=f'{label}: mean of 5 seeds, {mean[0]:.2f} at 0.5M, {mean[-1]:.2f} at 4M')
    ax.set_xlim(0, 4.2); ax.set_ylim(0, 10)
    ax.set_xlabel('Training decisions (millions)'); ax.set_ylabel('Tasks per episode (of 10)')
    ax.set_title('Multi-car reward test: periodic checks during training\n'
                 'thin lines = single seeds, 50 check episodes each; not the final test', fontsize=10, loc='left')
    ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / 'training_curves.png')
    print(HERE / 'training_curves.png')


if __name__ == '__main__':
    main()
