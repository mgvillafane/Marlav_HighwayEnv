"""Standalone PDF figures for training and frozen-model generalization results."""
import csv
import json
import math
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from task_wrapper.task_distribution import TASKS

TEAL, PURPLE, AMBER, RED = '#127C83', '#7152A1', '#BE8125', '#B94A48'


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def wilson(rate, count):
    z = 1.959963984540054
    denominator = 1 + z*z/count
    center = (rate + z*z/(2*count)) / denominator
    radius = z * math.sqrt(rate*(1-rate)/count + z*z/(4*count*count)) / denominator
    return max(0, center-radius), min(1, center+radius)


def rolling(values, window=100):
    values = np.asarray(values, dtype=float)
    sums = np.r_[0, np.cumsum(values)]
    ends = np.arange(1, len(values)+1)
    starts = np.maximum(0, ends-window)
    return (sums[ends]-sums[starts]) / (ends-starts)


def make_page(title, subtitle=''):
    fig = plt.figure(figsize=(11.7, 8.3), facecolor='white')
    fig.text(.055, .94, title, fontsize=21, weight='bold', color='#183642')
    fig.text(.055, .902, subtitle, fontsize=9.5, color='#526371')
    return fig


def paragraph(fig, x, y, text, *, width=110, size=10):
    fig.text(x, y, textwrap.fill(text, width), va='top', fontsize=size, linespacing=1.5, color='#293F4A')


def draw_table(fig, rect, columns, rows, *, size=10, widths=None):
    ax = fig.add_axes(rect)
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=columns, loc='center', cellLoc='center',
                     bbox=[0, 0, 1, 1], colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(size)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor('white')
        if row == 0:
            cell.set_facecolor('#214D60')
            cell.set_text_props(color='white', weight='bold')
        else:
            cell.set_facecolor('#EDF4F5' if row % 2 else '#F7F9FA')
        if column == 0:
            cell.set_text_props(ha='left')
    return table


def percent(value):
    return '-' if value is None else f'{100*value:.1f}%'


def transition_stats(attempts):
    totals = np.zeros((6, 6), dtype=int)
    successes = np.zeros((6, 6), dtype=int)
    previous = {}
    for attempt in attempts:
        seed = attempt['seed']
        if attempt['task_index']:
            before = previous[seed]
            assert before['success']
            a, b = TASKS.index(before['slot']), TASKS.index(attempt['slot'])
            totals[a, b] += 1
            successes[a, b] += int(attempt['success'])
        previous[seed] = attempt
    return totals, successes


def build_report(run_directory, output, *, pdf_name='results_report.pdf'):
    run_directory, output = Path(run_directory), Path(output)
    load = lambda path: json.loads(path.read_text(encoding='utf-8'))
    meta = load(run_directory / 'run.json')
    before = load(run_directory / 'evaluation_before.json')['summary']
    final = load(run_directory / 'evaluation.json')['summary']
    manifest = load(output / 'analysis.json')
    videos = load(output / 'videos.json')
    training = read_csv(run_directory / 'training_episodes.csv')
    steps = np.array([int(row['timesteps']) for row in training]) / 1e6
    fixed = load(output / 'fixed_independent.json') if (output / 'fixed_independent.json').exists() else None
    random_result = load(output / 'random_draws.json') if (output / 'random_draws.json').exists() else None
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titlesize': 11, 'axes.labelsize': 9,
                         'legend.fontsize': 8, 'pdf.fonttype': 42})
    page_number = 0
    with PdfPages(output / pdf_name, metadata={'Title': 'Task Wrapper: final training results and random-task evaluation',
                                               'Author': 'Task Wrapper experiment',
                                               'Subject': 'Frozen PPO checkpoint; training, independent evaluations and replay videos'}) as pdf:
        def save(fig, name):
            nonlocal page_number
            page_number += 1
            fig.text(.055, .035, f'November 30, 2026  |  {run_directory.name}  |  Page {page_number}',
                     fontsize=7, color='#6C7C86')
            pdf.savefig(fig)
            fig.savefig(output / f'{Path(pdf_name).stem}_{name}.png', dpi=150)
            plt.close(fig)

        fig = make_page('Task Wrapper: final training results', 'Final checkpoint, not a substituted earlier checkpoint')
        fig.text(.055, .82, f'{meta["total_lifetime_timesteps"]:,} lifetime steps', fontsize=23, color=TEAL, weight='bold')
        fig.text(.055, .767, f'+{meta["actual_timesteps"]:,} continuation steps  |  '
                 f'{meta["training_seconds"]/60:.1f} minutes  |  seed {meta["seed"]}', fontsize=13)
        paragraph(fig, .055, .71, 'Original task: BACK -> LEFT or RIGHT -> PASS on the selected side -> FRONT. '
                  'One constant-speed reference car, three lanes, 12-18 m/s traffic, randomized legal lanes, '
                  '60-second episode limit. PASS requires at least 15 m lead in the selected side lane.', width=126)
        draw_table(fig, [.055, .365, .89, .235],
                   ['Same 100 monitoring cases', 'Before continuation', 'Final checkpoint'],
                   [['Whole-sequence success', percent(before['overall']['success_rate']), percent(final['overall']['success_rate'])],
                    ['LEFT / RIGHT success', f'{percent(before["left"]["success_rate"])} / {percent(before["right"]["success_rate"])}',
                     f'{percent(final["left"]["success_rate"])} / {percent(final["right"]["success_rate"])}'],
                    ['Collision', percent(before['overall']['collision_rate']), percent(final['overall']['collision_rate'])],
                    ['Timeout', percent(before['overall']['timeout_rate']), percent(final['overall']['timeout_rate'])],
                    ['Mean completed stages (of four)', f'{before["overall"]["average_completed_tasks"]:.2f}',
                     f'{final["overall"]["average_completed_tasks"]:.2f}'],
                    ['Mean episode reward', f'{before["overall"]["average_reward"]:.2f}', f'{final["overall"]["average_reward"]:.2f}']],
                   widths=[.46, .27, .27])
        paragraph(fig, .055, .30, 'PPO: four environments, 4,000 transitions per rollout, minibatch 500, three epochs, '
                  'linear learning rate 3e-5 to 1e-5, clip 0.1, target KL 0.01, dropout zero. '
                  'The previous 1M-step final policy supplied the actor and critic; optimizer state was reset.', width=126)
        last100 = np.mean([int(row['success']) for row in training[-100:]])
        paragraph(fig, .055, .20, f'Last 100 sampled training episodes: {last100:.1%} success. '
                  'Training uses sampled actions; monitoring uses deterministic actions on repeated cases. '
                  'Monitoring seeds 10000-10099 also selected the best checkpoint, so monitoring is not an independent test.', width=126)
        fig.text(.055, .085, 'Checkpoint SHA256: ' + manifest['identity']['model_sha256'], fontsize=7.5, family='monospace')
        save(fig, 'overview')

        fig = make_page('Learning curves', 'X-axis: additional continuation decisions (millions); 1M prior steps are not plotted')
        positions = [[.07, .66, .39, .19], [.56, .66, .39, .19], [.07, .385, .39, .19],
                     [.56, .385, .39, .19], [.07, .11, .39, .19], [.56, .11, .39, .19]]
        axes = [fig.add_axes(position) for position in positions]
        for key, label, color in [('success', 'Success', TEAL), ('collision', 'Collision', RED),
                                   ('timeout', 'Timeout', '#718494'), ('route_violation', 'Route violation', AMBER)]:
            axes[0].plot(steps, 100*rolling([float(row[key]) for row in training]), label=label, color=color)
        axes[0].set(title='Training outcomes: last 100 episodes', ylabel='Percent', ylim=(0, 103))
        axes[0].legend(ncol=2)
        axes[1].plot(steps, rolling([float(row['reward']) for row in training]), color=TEAL)
        axes[1].set(title='Training reward: last 100 episodes', ylabel='Episode reward')
        for n, label, color in [(1, 'BACK', TEAL), (2, 'SIDE', PURPLE), (3, 'PASS', AMBER), (4, 'FRONT', '#345EAF')]:
            axes[2].plot(steps, 100*rolling([int(row['completed_tasks']) >= n for row in training]), label=label, color=color)
        axes[2].set(title='Cumulative stage completion: training', ylabel='Percent', ylim=(0, 103))
        axes[2].legend(ncol=4)
        checkpoints = [(0, before), (meta['actual_timesteps'], final)]
        for path in run_directory.glob('evaluation_*.json'):
            if path.stem.removeprefix('evaluation_').isdigit():
                checkpoints.append((int(path.stem.split('_')[1]), load(path)['summary']))
        checkpoints.sort(key=lambda pair: pair[0])
        for side, color in [('overall', TEAL), ('left', PURPLE), ('right', AMBER)]:
            axes[3].plot([step/1e6 for step, _ in checkpoints], [100*summary[side]['success_rate'] for _, summary in checkpoints],
                         marker='o', label=side.title(), color=color)
        axes[3].set(title='Repeated deterministic monitoring: 100 cases', ylabel='Success (%)', ylim=(0, 105))
        axes[3].legend(ncol=3)
        logs = read_csv(run_directory / 'progress.csv')
        for ax, key, label in [(axes[4], 'train/approx_kl', 'Approximate KL'), (axes[5], 'train/learning_rate', 'Learning rate')]:
            selected = [row for row in logs if row.get(key) and (row.get('time/total_timesteps') or row.get('progress/total_timesteps'))]
            xs = [float(row.get('time/total_timesteps') or row['progress/total_timesteps'])/1e6 for row in selected]
            ax.plot(xs, [float(row[key]) for row in selected], color=PURPLE if key.endswith('kl') else TEAL)
            ax.set(title=label, ylabel=label)
        axes[4].axhline(.01, color=AMBER, linestyle='--', linewidth=1, label='Target KL 0.01')
        axes[4].legend()
        for ax in axes:
            ax.set_xlabel('Continuation steps (millions)')
            ax.grid(alpha=.17)
        save(fig, 'learning_curves')

        if fixed:
            overall = fixed['summary']['overall']
            low, high = wilson(overall['success_rate'], fixed['episodes'])
            fig = make_page('Independent fixed-sequence evaluation',
                            f'{fixed["episodes"]} deterministic episodes; seeds {fixed["first_seed"]}-{fixed["first_seed"]+fixed["episodes"]-1}; unused in checkpoint selection')
            fig.text(.055, .82, f'{overall["success_rate"]:.1%} full-sequence success', fontsize=23, weight='bold', color=TEAL)
            paragraph(fig, .055, .755, f'95% Wilson interval: {low:.1%}-{high:.1%}. '
                      f'Mean successful episode: {overall["average_success_seconds"]:.2f} s. '
                      'The final 3M-lifetime-step policy is evaluated with its saved original environment settings.', width=126)
            rows = []
            for side in ('overall', 'left', 'right'):
                group = fixed['summary'][side]
                rows.append([side.title(), group['episodes'], percent(group['success_rate']), percent(group['collision_rate']),
                             percent(group['timeout_rate']), percent(group['route_violation_rate'])])
            draw_table(fig, [.055, .49, .89, .17], ['Cases', 'N', 'Success', 'Collision', 'Timeout', 'Route violation'], rows)
            data = read_csv(output / 'fixed_independent_episodes.csv')
            ax = fig.add_axes([.075, .13, .38, .26])
            times = [float(row['elapsed_seconds']) for row in data if int(row['success'])]
            ax.hist(times, bins=20, color=TEAL, edgecolor='white')
            ax.set(title='Completion times: successful episodes', xlabel='Simulation seconds', ylabel='Episodes')
            ax = fig.add_axes([.56, .13, .38, .26])
            for side, color in [('left', PURPLE), ('right', AMBER)]:
                selected = [row for row in data if row['side'] == side and int(row['success'])]
                ax.scatter([float(row['anchor_speed']) for row in selected], [float(row['elapsed_seconds']) for row in selected],
                           s=9, alpha=.4, color=color, label=side.title())
            ax.set(title='Traffic speed and completion time', xlabel='Reference-car speed (m/s)', ylabel='Simulation seconds')
            ax.legend()
            save(fig, 'fixed_evaluation')

        if random_result:
            overall = random_result['summary']['overall']
            count = random_result['episodes']
            low, high = wilson(overall['success_rate'], count)
            fig = make_page('Frozen trained model on random task draws',
                            f'{count} independent episodes; seeds {random_result["first_seed"]}-{random_result["first_seed"]+count-1}; no additional learning')
            fig.text(.055, .825, f'{overall["success_rate"]:.1%} complete all six tasks', fontsize=22, weight='bold', color=TEAL)
            fig.text(.055, .774, f'Mean completed: {overall["average_completed_tasks"]:.2f}/6  |  '
                     f'Collision {overall["collision_rate"]:.1%}  |  Timeout {overall["timeout_rate"]:.1%}  |  '
                     f'Route violation {overall["route_violation_rate"]:.1%}', fontsize=11)
            paragraph(fig, .055, .732, 'Six online uniform draws with replacement; 20 s per task. Target car in the center lane; '
                      'ego target speeds 5-25 m/s; PASS approach allowed and success bounded to 15-25 m lead. '
                      'The existing 76-input policy receives current-goal semantic inputs; new embeddings and task-budget inputs '
                      'are filtered out because this checkpoint was not trained with them.', width=130, size=9)
            tasks = random_result['task_summary']
            rows = [[task.upper().replace('_', ' '), tasks[task]['attempts'], percent(tasks[task]['success_rate']),
                     percent(tasks[task]['collision_rate']), percent(tasks[task]['timeout_rate']), percent(tasks[task]['route_violation_rate'])]
                    for task in TASKS]
            draw_table(fig, [.055, .405, .89, .205], ['Drawn task', 'Attempts', 'Completed', 'Collision', 'Timeout', 'Route violation'],
                       rows, size=9, widths=[.25, .12, .15, .15, .15, .18])
            ax = fig.add_axes([.075, .12, .39, .20])
            bottom = np.zeros(6)
            for key, label, color in [('success_rate', 'Completed', TEAL), ('timeout_rate', 'Timeout', AMBER),
                                       ('collision_rate', 'Collision', RED), ('route_violation_rate', 'Route violation', PURPLE)]:
                values = np.array([100*(tasks[task][key] or 0) for task in TASKS])
                ax.bar(np.arange(6), values, bottom=bottom, label=label, color=color)
                bottom += values
            ax.set(xticks=np.arange(6), xticklabels=['FRONT', 'BACK', 'LEFT', 'RIGHT', 'PASS L', 'PASS R'],
                   ylabel='Attempt outcomes (%)', ylim=(0, 103))
            ax.tick_params(axis='x', labelsize=8)
            ax.legend(ncol=2, fontsize=7, loc='upper left', bbox_to_anchor=(0, 1.27))
            ax = fig.add_axes([.57, .12, .37, .20])
            data = read_csv(output / 'random_draws_episodes.csv')
            counts = np.bincount([int(row['completed_tasks']) for row in data], minlength=7)
            ax.bar(np.arange(7), counts, color=TEAL)
            ax.set(xticks=np.arange(7), xlabel='Tasks completed before episode ended', ylabel='Episodes')
            fig.text(.055, .065, f'All-six success 95% Wilson interval: {low:.2%}-{high:.2%}. '
                     'Task rates condition on actual attempts; failed episodes stop drawing further tasks.', fontsize=8)
            save(fig, 'random_evaluation')

            attempts = load(output / 'random_draws_task_attempts.json')
            totals, successes = transition_stats(attempts)
            rates = np.divide(100*successes, totals, out=np.full((6, 6), np.nan), where=totals > 0)
            fig = make_page('Task transitions and failure locations', 'Completion rate of the next draw, conditional on reaching that transition')
            ax = fig.add_axes([.12, .22, .48, .58])
            cmap = plt.colormaps['viridis'].copy()
            cmap.set_bad('#E9ECEF')
            plot = ax.imshow(rates, vmin=0, vmax=100, cmap=cmap)
            labels = ['FRONT', 'BACK', 'LEFT', 'RIGHT', 'PASS L', 'PASS R']
            ax.set(xticks=np.arange(6), yticks=np.arange(6), xticklabels=labels, yticklabels=labels,
                   xlabel='Newly drawn task', ylabel='Previously completed task')
            for a in range(6):
                for b in range(6):
                    text = f'{rates[a,b]:.0f}%\nN={totals[a,b]}' if totals[a,b] else 'No cases'
                    ax.text(b, a, text, ha='center', va='center', fontsize=8,
                            color='white' if totals[a,b] and rates[a,b] < 65 else '#152C35')
            fig.colorbar(plot, ax=ax, fraction=.04, pad=.03, label='Next-task completion (%)')
            by_position = [(index, [attempt for attempt in attempts if attempt['task_index'] == index]) for index in range(6)]
            rows = [[index+1, len(selected), percent(np.mean([attempt['success'] for attempt in selected])) if selected else '-']
                    for index, selected in by_position]
            draw_table(fig, [.68, .49, .26, .29], ['Draw #', 'Attempts', 'Completed'], rows, size=9)
            worst = sorted([(successes[a,b]/totals[a,b], a, b) for a in range(6) for b in range(6) if totals[a,b] >= 10])[:4]
            lines = ['Lowest rates with at least 10 attempts:']
            for rate, a, b in worst:
                lines.append(f'{labels[a]} -> {labels[b]}: {rate:.0%} (N={totals[a,b]})')
            fig.text(.68, .42, '\n'.join(lines), va='top', fontsize=9, linespacing=1.7)
            paragraph(fig, .055, .14, 'No driver assistance was used. The simulation feasibility witnesses from preparation are separate '
                      'from these PPO evaluations. A task being physically reachable does not establish that this fixed-sequence policy '
                      'learned the transition. Empty cells were not observed before episodes terminated.', width=132, size=9)
            save(fig, 'transitions')
            write = {'training_steps': meta['actual_timesteps'], 'lifetime_steps': meta['total_lifetime_timesteps'],
                     'monitoring': final['overall'], 'fixed_independent': fixed['summary']['overall'] if fixed else None,
                     'random_draws': overall, 'task_summary': tasks,
                     'transition_attempts': totals.tolist(), 'transition_successes': successes.tolist(),
                     'all_six_success_wilson_95': [low, high]}
            (output / 'summary.json').write_text(json.dumps(write, indent=2) + '\n')

        fig = make_page('Replay videos', 'Every simulation tick recorded at 10 FPS; two-second final freeze; continuous vehicle identities verified')
        positions = [[.055, .61, .42, .18], [.535, .61, .42, .18], [.055, .29, .42, .18], [.535, .29, .42, .18]]
        if len(videos) > 4:
            positions = [[x, y, .42, .12] for y in (.70, .45, .20) for x in (.055, .535)]
        for index, video in enumerate(videos[:6]):
            x, y, width, height = positions[index]
            ax = fig.add_axes([x, y, width, height])
            ax.imshow(plt.imread(video['thumbnail']))
            ax.axis('off')
            fig.text(x, y + height + .025, f'{video["name"]}  |  seed {video["seed"]}', fontsize=11, weight='bold')
            fig.text(x, y-.025, f'{video["completed_tasks"]}/{video["task_count"]} completed; '
                     f'{video["seconds"]:.1f} s; {"success" if video["success"] else "episode failed"}', fontsize=9)
            paragraph(fig, x, y-.055, video['selection'], width=62, size=8)
        paragraph(fig, .055, .085 if len(videos) > 4 else .105, 'Videos illustrate individual cases. Fixed LEFT/RIGHT replays use the declared seed-7 centered scenario. '
                  'Random examples are selected as described above; their seeds and outcomes match the recorded evaluation. '
                  'The complete video index, raw episodes, task attempts, configurations and checkpoint hash are saved beside this PDF.',
                  width=132, size=9)
        save(fig, 'video_gallery')
    print(f'PDF written: {output / pdf_name} ({page_number} pages)', flush=True)
