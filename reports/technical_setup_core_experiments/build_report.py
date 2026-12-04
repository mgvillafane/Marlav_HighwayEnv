"""Build the capstone technical reference and draft slides from repository evidence.

Run with the project's Python environment. PDF-only dependencies can be installed
outside it and supplied using CAPSTONE_PDF_DEPS. --collect-only audits the model
and saves evidence.json without rendering the PDF. No experiment is trained.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
REPO = 'https://github.com/mgvillafane/Marlav_HighwayEnv'
DATE = '4 December 2026'
RUNS = {
    'random': 'ppo_random6_scratch_seed7_4m',
    'mixed4': 'ppo_mixed_static20_dynamic80_seed7_4m',
    'mixed7': 'ppo_mixed_static20_dynamic80_continue_seed7_3m',
}
REACH_SEEDS = [7, 10, 13, 16, 19, 22, 25, 28]
TCRIT7 = 2.364624251


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def wilson(rate, n):
    z = 1.959963984540054
    denominator = 1 + z*z/n
    midpoint = (rate + z*z/(2*n)) / denominator
    radius = z*math.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / denominator
    return [max(0, midpoint-radius), min(1, midpoint+radius)]


def window_curve(path, width=200000, fields=('success', 'collision', 'timeout'), *, budget=None):
    grouped = defaultdict(list)
    data = rows(path)
    for row in data:
        grouped[int(row['timesteps']) // width].append(row)
    limit = budget if budget is not None else max(int(row['timesteps']) for row in data)
    return [{'step': (i+1)*width, 'episodes': len(items),
             **{field: statistics.fmean(float(row[field]) for row in items) for field in fields}}
            for i, items in sorted(grouped.items()) if (i+1)*width <= limit]


def collect():
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from task_wrapper.experiment import make_sequence_env
    from task_wrapper.mixed_goals import MIXED_TOKENS
    from baseline_dynamic_waypoint.maneuver_guidance import NAVIGATION_FEATURES

    torch.set_num_threads(1)
    evidence = {'date': DATE, 'collected_utc': datetime.now(timezone.utc).isoformat(),
                'repo': REPO, 'head': git('rev-parse', 'HEAD'), 'branch': git('branch', '--show-current'),
                'local_changes': git('diff', '--name-only').splitlines(), 'sources': {}}

    def record(path):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        relative = path.relative_to(ROOT).as_posix()
        tracked = subprocess.run(['git', 'ls-files', '--error-unmatch', '--', relative], cwd=ROOT,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        evidence['sources'][relative] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                          'bytes': path.stat().st_size, 'tracked': tracked,
                                          'working_tree_differs': relative in evidence['local_changes']}
        return relative

    branch_text = git('ls-remote', '--heads', 'origin')
    evidence['remote_branches'] = [{'name': line.split()[1].removeprefix('refs/heads/'),
                                   'sha': line.split()[0]} for line in branch_text.splitlines()]
    assert next(row['sha'] for row in evidence['remote_branches'] if row['name'] == 'main') == evidence['head']
    for source in ('SHARED_BASELINE.md', 'task_wrapper/mixed_goals.py', 'task_wrapper/task_distribution.py',
                   'task_wrapper/transfer.py', 'task_wrapper/train.py', 'task_wrapper/launch_mixed_training.ps1',
                   'task_wrapper/mixed_tasks.json', 'task_wrapper/requirements-training.txt',
                   'baseline_waypoint/environment.py', 'baseline_dynamic_waypoint/environment.py',
                   'baseline_dynamic_waypoint/maneuver_guidance.py', 'baseline_DQN/fast_observation.py',
                   'baseline_dynamic_reach/config.py', 'baseline_dynamic_reach/train.py',
                   'baseline_dynamic_reach/holdtest.py', 'baseline_dynamic_reach/rescore.py',
                   'baseline_dynamic_reach/STEP10_PLAN.md', 'baseline_dynamic_reach/EXPERIMENT_NOTES.md'):
        record(source)

    task = {}
    for label, name in RUNS.items():
        directory = ROOT / 'task_wrapper/results' / name
        metadata = read_json(directory/'run.json')
        record(directory/'run.json')
        assert metadata['status'] == 'trained' and metadata['actual_timesteps'] == metadata['requested_timesteps']
        item = {'name': name, 'metadata': metadata, 'evaluations': {}}
        for filename in ('evaluation_before.json', 'evaluation.json', 'holdout_mixed.json',
                         'holdout_static.json', 'holdout_dynamic.json', 'best_evaluation.json'):
            if (directory/filename).exists():
                value = read_json(directory/filename)
                record(directory/filename)
                item['evaluations'][filename.removesuffix('.json')] = value
                if filename.startswith('holdout_'):
                    summary = value['summary']['overall']
                    summary['success_wilson95'] = wilson(summary['success_rate'], summary['episodes'])
        monitoring = []
        for path in directory.glob('evaluation_*.json'):
            match = re.fullmatch(r'evaluation_(\d+)\.json', path.name)
            if match:
                result = read_json(path)
                assert result['first_seed'] == 10000 and result['episodes'] == 100
                monitoring.append({'step': int(match[1]), 'summary': result['summary']['overall'],
                    'task_summary': result.get('task_summary', {}),
                    'goal_type_summary': result.get('goal_type_summary', {})})
                record(path)
        for key, step in (('evaluation_before', 0), ('evaluation', metadata['actual_timesteps'])):
            result = item['evaluations'][key]
            monitoring.append({'step': step, 'summary': result['summary']['overall'],
                'task_summary': result.get('task_summary', {}), 'goal_type_summary': result.get('goal_type_summary', {})})
        item['monitoring'] = sorted(monitoring, key=lambda row: row['step'])
        item['training_bins'] = window_curve(directory/'training_episodes.csv', 100000,
            ('success', 'collision', 'timeout', 'completed_tasks'), budget=metadata['actual_timesteps'])
        record(directory/'training_episodes.csv')
        if label != 'random':
            for key in ('mixed', 'static', 'dynamic'):
                evaluation = item['evaluations']['holdout_'+key]
                assert evaluation['first_seed'] == (30000 if key == 'mixed' else 31000)
                episode_path = directory/f'holdout_{key}_episodes.csv'
                episode_rows = rows(episode_path)
                summary = evaluation['summary']['overall']
                assert len(episode_rows) == summary['episodes']
                for flag, metric in (('success', 'success_rate'), ('collision', 'collision_rate'), ('timeout', 'timeout_rate')):
                    assert math.isclose(statistics.fmean(float(row[flag]) for row in episode_rows), summary[metric])
                record(episode_path)
        task[label] = item
    random_test = ROOT/'task_wrapper/results'/RUNS['random']/'independent_20261203/comparison.json'
    evidence['random_independent'] = read_json(random_test)
    record(random_test)
    evidence['task_runs'] = task

    old = rows(ROOT/'task_wrapper/results'/RUNS['mixed4']/'holdout_mixed_episodes.csv')
    new = rows(ROOT/'task_wrapper/results'/RUNS['mixed7']/'holdout_mixed_episodes.csv')
    assert [row['seed'] for row in old] == [row['seed'] for row in new]
    evidence['mixed_7m_vs_4m'] = {
        'same_evaluation_seeds': True, 'episodes': len(old),
        'success_change_pp': 100*statistics.fmean(int(b['success'])-int(a['success']) for a,b in zip(old,new)),
        'wins': sum(int(b['success']) > int(a['success']) for a,b in zip(old,new)),
        'losses': sum(int(b['success']) < int(a['success']) for a,b in zip(old,new)),
        'scope': 'Descriptive paired episodes for one training seed; evaluation seed ranges reused after continuation.'}

    hold_path = ROOT/'baseline_dynamic_reach/results/step10/holdtest.json'
    hold = read_json(hold_path)
    rescore = read_json(ROOT/'baseline_dynamic_reach/results/step10/rescore.json')
    record(hold_path)
    record('baseline_dynamic_reach/results/step10/rescore.json')
    record('baseline_dynamic_reach/results/step10/feasibility/summary.json')
    assert hold['seeds'] == REACH_SEEDS and hold['episodes'] == 500 and hold['first_seed'] == 80000
    for label in ('scratch', 'finetune', 'zero_shot'):
        assert math.isclose(statistics.fmean(hold['per_seed_success'][label]), hold['policies'][label]['success_rate'])
    arm_stages = ('E1_n256_h10', 'O2_c1w0t4_n256_h10', 'O3_c1w0t4_n256_h10', 'F3_c1w0t4_n256_h10')
    curves = {}
    for arm in arm_stages:
        per_seed = {}
        for seed in REACH_SEEDS:
            name = f'{arm}_seed{seed}'
            directory = ROOT/'baseline_dynamic_reach/results'/name
            meta = read_json(directory/'run.json')
            assert meta['status'] == 'trained'
            assert meta['environment']['goal_config']['hold_seconds'] == 1.0
            assert meta['environment']['goal_config']['goal_sampling'] == 'slot_first'
            curve = window_curve(directory/'training_episodes.csv')
            assert len(curve) == 10
            per_seed[str(seed)] = curve
            record(directory/'run.json')
            record(directory/'training_episodes.csv')
        mean = []
        for i in range(10):
            values = [per_seed[str(seed)][i]['success'] for seed in REACH_SEEDS]
            average = statistics.fmean(values)
            half = TCRIT7*statistics.stdev(values)/math.sqrt(8)
            mean.append({'step': (i+1)*200000, 'mean': average,
                         'seed_mean_ci95': [max(0, average-half), min(1, average+half)],
                         'per_seed': values})
        curves[arm] = mean
    for i, saved in enumerate(hold['training_curves']):
        assert math.isclose(curves['O3_c1w0t4_n256_h10'][i]['mean'], saved['scratch'], abs_tol=1e-12)
        assert math.isclose(curves['F3_c1w0t4_n256_h10'][i]['mean'], saved['finetune'], abs_tol=1e-12)
    evidence['reach'] = {'holdtest': hold, 'rescore': rescore, 'curves': curves,
        'feasibility': read_json(ROOT/'baseline_dynamic_reach/results/step10/feasibility/summary.json')}

    model_path = ROOT/'task_wrapper/models'/f'{RUNS["mixed7"]}.zip'
    model = PPO.load(model_path, device='cpu')
    metadata = task['mixed7']['metadata']
    env = make_sequence_env(metadata['environment'])
    try:
        observation, _ = env.reset(seed=7)
        tensor, _ = model.policy.obs_to_tensor(observation)
        with torch.no_grad():
            feature_tensor = model.policy.features_extractor(tensor)
        raw_start = feature_start = 0
        layout = []
        for key, extractor in model.policy.features_extractor.extractors.items():
            raw_size = int(np.prod(env.observation_space[key].shape))
            encoded_size = int(getattr(extractor, 'output_dim', raw_size))
            layout.append({'key': key, 'shape': list(env.observation_space[key].shape),
                'dtype': str(env.observation_space[key].dtype), 'raw_range': [raw_start, raw_start+raw_size],
                'encoded_range': [feature_start, feature_start+encoded_size],
                'raw_size': raw_size, 'encoded_size': encoded_size})
            raw_start += raw_size
            feature_start += encoded_size
        assert raw_start == 81 and feature_start == 88 and list(feature_tensor.shape) == [1, 88]
        assert env.observation_space.contains(observation)
        evidence['observation'] = {'raw_size': raw_start, 'encoded_size': feature_start, 'layout': layout,
            'tokens': list(MIXED_TOKENS), 'navigation_feature_names': list(NAVIGATION_FEATURES),
            'sample_seed': 7, 'sample': {key: value.tolist() for key,value in observation.items()},
            'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest()}
    finally:
        env.close()
    static_config = deepcopy(metadata['environment'])
    static_config['goal_config']['task_distribution']['static_probability'] = 1.0
    static = make_sequence_env(static_config)
    try:
        observation, _ = static.reset(seed=7)
        assert observation['slot'].tolist() == [0, 0, 0, 0, 1]
        assert observation['task_progress'].tolist() == [0, 0, 0, 0, 0, 1]
        assert int(observation['active_task_token'][0]) == 7
        goal = static.base.goal_position.copy()
        for _ in range(5):
            static.step(1)
            np.testing.assert_array_equal(goal, static.base.goal_position)
        evidence['observation']['static_one_hot_verified'] = True
        evidence['observation']['static_position_fixed_over_steps'] = 5
    finally:
        static.close()
    from baseline_dynamic_waypoint.single_car import SingleCarWaypointEnv
    from task_wrapper.experiment import OvertakeSequenceEnv
    from task_wrapper.passing import PassingSequenceEnv
    legacy_config = deepcopy(metadata['environment'])
    legacy_config['goal_config'].pop('task_distribution', None)
    legacy_config['goal_config'].pop('pass_task', None)
    core = SingleCarWaypointEnv(**legacy_config)
    visit = OvertakeSequenceEnv(legacy_config)
    passing_config = deepcopy(legacy_config)
    passing_config['goal_config']['pass_task'] = {'clearance': 15., 'route_penalty': 50., 'conditioning': 'side'}
    passing = PassingSequenceEnv(passing_config)
    raw_width = lambda obj: sum(int(np.prod(space.shape)) for space in obj.observation_space.spaces.values())
    widths = {'core': raw_width(core), 'maneuver': raw_width(visit.base),
              'visit': raw_width(visit), 'passing': raw_width(passing)}
    for obj in (core, visit, passing):
        obj.close()
    assert widths == {'core': 53, 'maneuver': 69, 'visit': 73, 'passing': 76}, widths
    evidence['observation']['historical_widths_verified'] = widths
    (OUT/'evidence.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')
    print('Evidence saved: 81 raw values -> 88 features; 32 hold runs audited; mixed test counts verified.', flush=True)
    return evidence


def make_figures(evidence):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.titlesize': 12, 'axes.labelsize': 11, 'legend.fontsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#b7c4d0',
        'axes.labelcolor': '#23374d', 'text.color': '#23374d', 'xtick.color': '#42566c',
        'ytick.color': '#42566c', 'grid.color': '#e7ecf1', 'figure.facecolor': 'white',
        'savefig.facecolor': 'white'})
    teal, blue, amber, red, violet = '#007f86', '#3264ab', '#d98b22', '#cd6263', '#7657a7'
    figures = {}

    def finish(key, fig):
        output = BytesIO()
        fig.savefig(output, format='png', dpi=230, bbox_inches='tight', pad_inches=.13)
        plt.close(fig)
        figures[key] = output.getvalue()

    r = evidence['reach']['rescore']
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    conditions = ['control', 'hold05', 'hold10', 'hold20']
    x = [.1, .5, 1., 2.]
    y = [r['conditions'][key]['ppo']['success_rate']*100 for key in conditions]
    cis = [r['conditions'][key]['ppo']['success_ci95'] for key in conditions]
    ax.errorbar(x, y, yerr=[[v-100*ci[0] for v,ci in zip(y,cis)],
                           [100*ci[1]-v for v,ci in zip(y,cis)]], color=blue, lw=2.4,
                marker='o', ms=7, capsize=4)
    for xx, yy in zip(x,y):
        ax.annotate(f'{yy:.2f}%', (xx,yy), xytext=(0,10), textcoords='offset points', ha='center', weight='bold')
    ax.set(xlabel='Required continuous hold (seconds)', ylabel='Single-goal success (%)',
           ylim=(0,103), xticks=x)
    ax.grid(axis='y')
    ax.text(.97,.87,'Frozen reach policies; no retraining\n8 training seeds × 500 episodes',
            transform=ax.transAxes, ha='right', fontsize=10,
            bbox=dict(facecolor='#f0f5fa',edgecolor='none',pad=8))
    fig.tight_layout()
    finish('hold_sensitivity',fig)

    curves = evidence['reach']['curves']
    fig, ax = plt.subplots(figsize=(8.8,3.7))
    for arm,label,color in [('O3_c1w0t4_n256_h10','Scratch pipeline: full-task round',teal),
                            ('F3_c1w0t4_n256_h10','Fine-tune from reach policy',blue)]:
        series=curves[arm]
        xx=[row['step']/1e6 for row in series]
        yy=[row['mean']*100 for row in series]
        ax.plot(xx,yy,'o-',color=color,lw=2,label=label,ms=4)
        ax.fill_between(xx,[row['seed_mean_ci95'][0]*100 for row in series],
                        [row['seed_mean_ci95'][1]*100 for row in series],color=color,alpha=.12)
    ax.set(xlabel='Additional full-task training in the final round (million steps)',
           ylabel='Training-episode success (%)',ylim=(25,101), xlim=(0,2.04))
    ax.grid(axis='y');ax.legend(loc='lower right')
    ax.text(.03,.08,'200k-step bins; mean ± 95% t interval across 8 seeds\nPrior exposure: scratch 4M hold practice; fine-tune 6M reach',
            transform=ax.transAxes, fontsize=9.5, bbox=dict(facecolor='white',edgecolor='none',alpha=.95,pad=5))
    fig.tight_layout();finish('hold_learning',fig)

    hold=evidence['reach']['holdtest']
    fig, ax=plt.subplots(figsize=(8.8,3.7))
    labels=['zero_shot','scratch','finetune']
    colors=[amber,teal,blue]
    for i,(label,color) in enumerate(zip(labels,colors)):
        values=hold['per_seed_success'][label]
        mean=statistics.fmean(values)*100
        ax.bar(i,mean,width=.55,color=color,alpha=.23,zorder=1)
        ax.scatter([i+(j-3.5)*.022 for j in range(8)],[v*100 for v in values],color=color,s=32,zorder=3)
        ax.text(i,mean+3.8,f'{mean:.2f}%',ha='center',weight='bold',color=color)
    for i,(a,b) in enumerate(zip(hold['per_seed_success']['scratch'],hold['per_seed_success']['finetune'])):
        ax.plot([1,2],[a*100,b*100],color=teal if b>a else red,alpha=.5,lw=1,zorder=2)
        if evidence['reach']['holdtest']['seeds'][i]==16:
            ax.annotate('seed 16',(2,b*100),xytext=(15,-8),textcoords='offset points',fontsize=9,color=red)
    ax.set(xticks=[0,1,2],xticklabels=['Reach policy\nzero-shot','Scratch pipeline\n6M nominal total','Fine-tune\n6M pretrain + 2M'],
           ylabel='Single-goal held-out success (%)',ylim=(0,108),xlim=(-.5,2.65))
    ax.grid(axis='y')
    ax.text(.02,.94,'Fine-tune − scratch: +3.75 pp; paired 95% CI −6.44 to +13.94; p = .413',
            transform=ax.transAxes,fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=3))
    fig.tight_layout();finish('hold_endpoints',fig)

    fig, axes=plt.subplots(2,2,figsize=(9.0,6.0),sharex=True)
    for phase,color,offset,label in [('mixed4',teal,0,'Initial 4M'),('mixed7',blue,4,'3M continuation')]:
        run=evidence['task_runs'][phase]
        monitor=run['monitoring']
        xx=[offset+row['step']/1e6 for row in monitor]
        axes[0,0].plot(xx,[100*row['summary']['success_rate'] for row in monitor],'o-',color=color,lw=1.8,ms=3,label=label)
        axes[0,1].plot(xx,[100*row['summary']['collision_rate'] for row in monitor],'o-',color=color,lw=1.8,ms=3,label=label+' collision')
        axes[0,1].plot(xx,[100*row['summary']['timeout_rate'] for row in monitor],':',color=color,lw=1.8,label=label+' timeout')
        for goal,style,c in [('static','-',violet),('dynamic','--',amber)]:
            axes[1,0].plot(xx,[100*row['goal_type_summary'][goal]['success_rate'] for row in monitor],style,color=c,lw=1.8,
                           label=goal.title() if offset==0 else None)
        axes[1,1].plot(xx,[row['summary']['average_completed_tasks'] for row in monitor],'o-',color=color,lw=1.8,ms=3)
        training=run['training_bins']
        axes[0,0].plot([offset+row['step']/1e6 for row in training],[100*row['success'] for row in training],
                       color=color,alpha=.25,lw=1,label='Training (100k bins)' if offset==0 else None)
    titles=['All six tasks: episode success','Episode collisions and timeouts',
            'Success per drawn task, by goal type','Mean completed tasks per episode']
    for ax,title in zip(axes.flat,titles):
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
        ax.axvline(4,color='#8f9da9',ls='--',lw=1)
        ax.grid(axis='y');ax.set_xlim(0,7.05)
    axes[0,0].set_ylim(0,100);axes[0,1].set_ylim(0,100);axes[1,0].set_ylim(0,105);axes[1,1].set_ylim(0,6)
    axes[0,0].set_ylabel('Percent');axes[1,0].set_ylabel('Percent')
    axes[0,0].legend(fontsize=8,loc='upper left');axes[1,0].legend(fontsize=9,loc='lower right')
    axes[0,1].legend(fontsize=7.5,loc='upper right',ncol=1)
    for ax in axes[1]:ax.set_xlabel('Mixed-goal training (million steps)')
    fig.tight_layout(h_pad=2.0);finish('mixed_learning',fig)

    fig,axes=plt.subplots(1,2,figsize=(10,3.2))
    for phase,color,offset,label in [('mixed4',teal,0,'First 4M'),('mixed7',blue,4,'Continuation')]:
        monitor=evidence['task_runs'][phase]['monitoring']
        xx=[offset+row['step']/1e6 for row in monitor]
        axes[0].plot(xx,[100*row['summary']['success_rate'] for row in monitor],'o-',color=color,lw=2,ms=3,label=label)
        for goal,style,c in [('static','-',violet),('dynamic','--',amber)]:
            axes[1].plot(xx,[100*row['goal_type_summary'][goal]['success_rate'] for row in monitor],style,color=c,lw=2,
                         label=goal.title() if offset==0 else None)
    for ax,title in zip(axes,['All-six episode success','Per-drawn-task completion']):
        ax.set_title(title,loc='left',fontweight='bold');ax.axvline(4,color='#8f9da9',ls='--',lw=1)
        ax.set(xlim=(0,7.05),ylim=(0,105),xlabel='Mixed-goal training (million steps)',ylabel='Percent')
        ax.legend(loc='lower right',fontsize=10);ax.grid(axis='y')
    fig.tight_layout();finish('mixed_slide',fig)

    fig, ax=plt.subplots(figsize=(8.8,3.7))
    ticks=[];tick_labels=[]
    for i,(key,title) in enumerate([('mixed','20/80 mixed\n300 episodes'),('static','Static only\n100 episodes'),('dynamic','Dynamic only\n100 episodes')]):
        for j,(phase,short) in enumerate([('mixed4','4M'),('mixed7','7M')]):
            x=i*2.8+j*.9
            s=evidence['task_runs'][phase]['evaluations']['holdout_'+key]['summary']['overall']
            bottom=0
            for flag,color in [('success_rate',teal),('collision_rate',red),('timeout_rate',amber)]:
                value=s[flag]*100
                ax.bar(x,value,bottom=bottom,width=.68,color=color,
                       label=flag.replace('_rate','').title() if i==0 and j==0 else None)
                if value>10:ax.text(x,bottom+value/2,f'{value:.1f}',ha='center',va='center',color='white',fontsize=10,weight='bold')
                bottom+=value
            ticks.append(x);tick_labels.append(short)
        ax.text(i*2.8+.45,-22,title,ha='center',va='top',fontsize=10)
    ax.set(xticks=ticks,xticklabels=tick_labels,ylabel='Episode outcome (%)',ylim=(0,104))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.12),ncol=3,frameon=False)
    ax.spines['bottom'].set_visible(False);ax.grid(False)
    fig.subplots_adjust(bottom=.3,top=.87,left=.09,right=.98)
    finish('mixed_endpoints',fig)
    return figures


class PDFDocument:
    def __init__(self, path, evidence):
        from reportlab.pdfgen import canvas
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.colors import HexColor
        import matplotlib
        fonts=Path(matplotlib.get_data_path())/'fonts/ttf'
        for name,file in [('Body','DejaVuSans.ttf'),('Bold','DejaVuSans-Bold.ttf'),('Mono','DejaVuSansMono.ttf')]:
            pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
        pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Body',boldItalic='Bold')
        self.c=canvas.Canvas(str(path),pagesize=(595.28,841.89),pageCompression=1)
        self.c.setTitle('Technical Setup & Core Experiments — HighwayEnv Automaton')
        self.c.setAuthor('Capstone project | Repository evidence synthesis')
        self.c.setSubject('Repository setup, exact observation vector, ablation evidence, learning curves, and draft slides')
        self.c.setCreator('Reproducible report from repository source and saved experiment artifacts')
        self.H=HexColor
        self.ParagraphStyle=ParagraphStyle
        self.evidence=evidence;self.page_number=0;self.pages=[];self.active=False
        self.navy='#17324c';self.teal='#007f86';self.blue='#3264ab';self.gray='#52677d'

    def footer(self):
        if not self.active:return
        c=self.c
        c.setStrokeColor(self.H('#d8e1ea'));c.setLineWidth(.6)
        c.line(42,43,self.w-42,43)
        c.setFont('Body',7.3 if not self.slide else 9)
        c.setFillColor(self.H(self.gray))
        c.drawString(42,28,self.footer_text)
        c.drawRightString(self.w-42,28,f'{self.page_number:02d}')
        if self.sources:
            c.setFont('Body',7 if not self.slide else 8)
            c.drawString(42,53,'Sources: '+self.sources)

    def page(self,title,section='TECHNICAL REFERENCE',subtitle='',*,slide=False,sources=''):
        if self.active:
            self.footer();self.c.showPage()
        self.slide=slide;self.w,self.h=((960,540) if slide else (595.28,841.89))
        self.c.setPageSize((self.w,self.h));self.page_number+=1;self.active=True
        self.sources=sources
        self.footer_text=('DRAFT SLIDES  |  ' if slide else '')+DATE+'  |  '+self.evidence['head'][:8]+' + local continuation'
        self.pages.append({'number':self.page_number,'title':title,'slide':slide})
        c=self.c;c.setFillColor(self.H('#ffffff'));c.rect(0,0,self.w,self.h,fill=1,stroke=0)
        c.setFillColor(self.H(self.teal));c.rect(0,self.h-9,self.w,9,fill=1,stroke=0)
        c.setFillColor(self.H(self.gray));c.setFont('Bold',9 if not slide else 10)
        c.drawString(42,self.h-36,section)
        c.setFillColor(self.H(self.navy));c.setFont('Bold',22 if not slide else 27)
        c.drawString(42,self.h-75,title)
        self.x=42;self.cw=self.w-84;self.y=self.h-104
        if subtitle:self.p(subtitle,size=10 if not slide else 13,gap=12,color=self.gray)
        key=f'p{self.page_number}'
        c.bookmarkPage(key);c.addOutlineEntry(f'{self.page_number:02d}  {title}',key,0,False)

    def ensure(self,height):
        if self.y-height<68:
            raise ValueError(f'Page {self.page_number} ({self.pages[-1]["title"]}) overflows by {68-self.y+height:.1f} pt')

    def p(self,text,*,size=10.2,leading=None,gap=8,color=None,bold=False,width=None):
        from reportlab.platypus import Paragraph
        width=width or self.cw
        style=self.ParagraphStyle('paragraph',fontName='Bold' if bold else 'Body',fontSize=size,
            leading=leading or size*1.42,textColor=self.H(color or self.navy),spaceAfter=0,splitLongWords=1)
        paragraph=Paragraph(text,style)
        _,height=paragraph.wrap(width,10000)
        self.ensure(height+gap)
        paragraph.drawOn(self.c,self.x,self.y-height)
        self.y-=height+gap
        return height

    def heading(self,text):self.p(text,size=12.2,bold=True,gap=8,color=self.teal)

    def bullets(self,items,*,size=10.2,gap=7):
        for item in items:self.p('• '+item,size=size,gap=gap)

    def table(self,headers,data,widths,*,font=8.4,leading=None,pad=5):
        from reportlab.platypus import Paragraph,Table,TableStyle
        styles=[]
        for header in (True,False):
            styles.append(self.ParagraphStyle('cell',fontName='Bold' if header else 'Body',fontSize=font,
                leading=leading or font*1.32,textColor=self.H('#ffffff' if header else self.navy),splitLongWords=1))
        cells=[[Paragraph(str(value),styles[0]) for value in headers]]
        cells.extend([[Paragraph(str(value),styles[1]) for value in row] for row in data])
        total=sum(widths)
        table=Table(cells,colWidths=[self.cw*w/total for w in widths],hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),self.H(self.navy)),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[self.H('#f0f5f9'),self.H('#ffffff')]),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),pad),
            ('RIGHTPADDING',(0,0),(-1,-1),pad),('TOPPADDING',(0,0),(-1,-1),pad),
            ('BOTTOMPADDING',(0,0),(-1,-1),pad),
            ('LINEBELOW',(0,0),(-1,0),.6,self.H('#ffffff')),
        ]))
        _,height=table.wrap(self.cw,10000)
        self.ensure(height+11);table.drawOn(self.c,self.x,self.y-height);self.y-=height+11

    def box(self,title,text,*,tone='teal',size=10.0):
        from reportlab.platypus import Paragraph,Table,TableStyle
        color={'teal':'#e9f6f4','amber':'#fff3df','blue':'#edf3fb'}[tone]
        style=self.ParagraphStyle('box',fontName='Body',fontSize=size,leading=size*1.45,textColor=self.H(self.navy))
        table=Table([[Paragraph('<b>'+title+'</b><br/>'+text,style)]],colWidths=[self.cw])
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),self.H(color)),
            ('BOX',(0,0),(-1,-1),.5,self.H('#d6e5eb')),
            ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),
            ('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),9)]))
        _,height=table.wrap(self.cw,10000);self.ensure(height+12)
        table.drawOn(self.c,self.x,self.y-height);self.y-=height+12

    def code(self,text,*,size=8.0):
        from reportlab.platypus import Preformatted
        style=self.ParagraphStyle('code',fontName='Mono',fontSize=size,leading=size*1.4,textColor=self.H(self.navy))
        block=Preformatted(text,style,maxLineLength=int(self.cw/(size*.605)),splitChars=' /')
        _,height=block.wrap(self.cw-18,10000);self.ensure(height+25)
        self.c.setFillColor(self.H('#eff3f7'));self.c.roundRect(self.x,self.y-height-16,self.cw,height+16,4,fill=1,stroke=0)
        block.drawOn(self.c,self.x+9,self.y-height-7);self.y-=height+25

    def figure(self,data,*,height=None):
        from PIL import Image
        from reportlab.lib.utils import ImageReader
        size=Image.open(BytesIO(data)).size
        natural_height=self.cw*size[1]/size[0]
        height=min(height,natural_height) if height else natural_height
        width=height*size[0]/size[1]
        self.ensure(height+9)
        self.c.drawImage(ImageReader(BytesIO(data)),self.x+(self.cw-width)/2,self.y-height,width=width,height=height)
        self.y-=height+9

    def scene(self,height=170):
        self.ensure(height+10)
        c=self.c;x,y,w,h=self.x,self.y-height,self.cw,height
        c.setFillColor(self.H('#edf2f6'));c.roundRect(x,y,w,h,7,fill=1,stroke=0)
        lane_h=(h-32)/3
        for lane in range(3):
            cy=y+h-20-(lane+.5)*lane_h
            c.setFont('Body',8 if not self.slide else 12);c.setFillColor(self.H(self.gray))
            c.drawString(x+8,cy-3,f'Lane {lane}')
            if lane<2:
                c.setStrokeColor(self.H('#becbd7'));c.setDash(5,5)
                c.line(x+58,cy-lane_h/2,w+x-8,cy-lane_h/2);c.setDash()
        mid=y+h-20-1.5*lane_h
        for px,color,label in [(x+w*.24,'#3264ab','EGO'),(x+w*.52,'#d98b22','TARGET')]:
            c.setFillColor(self.H(color));c.roundRect(px-17,mid-9,34,18,4,fill=1,stroke=0)
            c.setFont('Bold',8 if not self.slide else 11);c.drawCentredString(px,mid+15,label)
        goals=[(.41,1,'BACK'),(.65,1,'FRONT'),(.52,0,'LEFT'),(.52,2,'RIGHT'),(.69,0,'PASS L'),(.69,2,'PASS R'),(.86,0,'STATIC')]
        for frac,lane,label in goals:
            px=x+w*frac;cy=y+h-20-(lane+.5)*lane_h
            c.setStrokeColor(self.H('#7657a7' if label=='STATIC' else '#007f86'));c.setLineWidth(1.4)
            c.roundRect(px-10,cy-10,20,20,2,fill=0,stroke=1)
            c.setFillColor(self.H('#7657a7' if label=='STATIC' else '#007f86'))
            c.setFont('Bold',7.3 if not self.slide else 10);c.drawCentredString(px,cy-22,label)
        self.y-=height+10

    def timeline(self,height=137):
        self.ensure(height+10)
        c=self.c;x=self.x;y=self.y;w=self.cw
        left=115 if not self.slide else 180
        scale=(w-left-15)/8
        for label,segments,dy in [
            ('Scratch pipeline',[(0,2,'#85c5bc','Easy / success'),(2,2,'#3ca297','Easy / reward'),(4,2,'#007f86','Full / hold')],30),
            ('Fine-tune',[(0,6,'#b0c3df','Reach pretraining'),(6,2,'#3264ab','Full / hold')],78)]:
            c.setFont('Bold',9 if not self.slide else 13);c.setFillColor(self.H(self.navy));c.drawString(x,y-dy-13,label)
            for start,length,color,text in segments:
                c.setFillColor(self.H(color));c.roundRect(x+left+start*scale,y-dy-27,length*scale-2,28,3,fill=1,stroke=0)
                c.setFillColor(self.H('#17324c' if color in ('#85c5bc','#b0c3df') else '#ffffff'))
                c.setFont('Body',7 if not self.slide else 11);c.drawCentredString(x+left+(start+length/2)*scale,y-dy-17,text)
        c.setFont('Body',8 if not self.slide else 11);c.setFillColor(self.H(self.gray))
        c.setStrokeColor(self.H('#b7c4d0'));c.setLineWidth(.5)
        c.line(x+left,y-111,x+left+8*scale,y-111)
        for tick in (0,2,4,6,8):
            tx=x+left+tick*scale
            c.line(tx,y-109,tx,y-113)
            c.drawCentredString(tx,y-124,str(tick))
        c.setFont('Body',7 if not self.slide else 10)
        c.drawCentredString(x+left+4*scale,y-138,'Total nominal exposure (million environment steps)')
        self.y-=height+10

    def finish(self):
        self.footer();self.c.save()


def pct(value, decimals=1):
    return f'{100*value:.{decimals}f}%'


def link(label,url):
    return f'<link href="{escape(url)}" color="#3264ab">{escape(label)}</link>'


def write_reference(p,e,f):
    head=e['head'];blob=f'{REPO}/blob/{head}/'
    h=e['reach']['holdtest'];r=e['reach']['rescore']
    m4=e['task_runs']['mixed4'];m7=e['task_runs']['mixed7']
    s4=m4['evaluations']['holdout_mixed']['summary']['overall']
    s7=m7['evaluations']['holdout_mixed']['summary']['overall']
    p.page('Technical Setup & Core Experiments','REPOSITORY REVIEW + PRESENTATION DRAFT',
           'HighwayEnv Automaton • implementation, evidence and decisions',sources='S1–S12')
    p.p('A single policy for six online tasks, with fixed and moving goals.',size=19,leading=26,bold=True,gap=17)
    p.box('What this PDF contains',
          'Part I documents repositories and commands, the exact observation vector, the static-waypoint decision, '
          'and the available ablation evidence. Part II is a 12-slide presentation draft with the same figures and source IDs.')
    p.table(['Verified finding','Scope'],[
        [f'<b>{pct(s7["success_rate"],2)}</b> finish all six tasks',
         'Final 7M mixed-goal model; 300 test episodes; one training seed.'],
        ['<b>81 raw values → 88 policy features</b>',
         'The scalar task token is replaced by an 8-dimensional embedding.'],
        [f'<b>{pct(h["policies"]["finetune"]["success_rate"],2)}</b> / <b>{pct(h["policies"]["scratch"]["success_rate"],2)}</b>',
         'Fine-tune / scratch pipeline on the separate 1 s single-goal hold task; eight training seeds.'],
        ['<b>Fine-tune advantage remains inconclusive</b>',
         'Paired +3.75 percentage points; 95% interval −6.44 to +13.94; p = .413.'],
    ],[.49,.51],font=10,pad=8)
    p.heading('How to read the evidence')
    p.bullets([
        '<b>Implemented:</b> the 20% static / 80% dynamic mixture and STATIC observation entries are in code.',
        '<b>Measured:</b> curves and outcomes are reconstructed from saved CSV/JSON artifacts, with input hashes in evidence.json.',
        '<b>Proposed:</b> matched controls and the shared-baseline process are recommendations, not completed ablations or recorded team approval.',
    ])
    p.p('The single-goal reach study and the six-goal Task Wrapper use different traffic, criteria and outcome definitions. '
        'Their success percentages are not interchangeable.',size=10,color=p.gray)

    p.page('Repositories and branch status',subtitle='GitHub tips verified directly with git ls-remote; source snapshot '+head[:12],sources='S1, S12')
    p.p('<b>Canonical project:</b> '+link(REPO,REPO)+'<br/>'
        '<b>Legacy clone URL:</b> https://github.com/mgvillafane/HighwayEnv-Automaton- (redirects to the canonical repository).')
    p.table(['Workstream / link','Role and status'],[
        [link('task_wrapper/',blob+'task_wrapper/'),'Current six-task baseline implementation; local native-resume extension.'],
        [link('baseline_dynamic_reach/',blob+'baseline_dynamic_reach/'),'Merged historical reach/hold study; its own plan freezes further training in this environment.'],
        [link('baseline_dynamic_waypoint/',blob+'baseline_dynamic_waypoint/'),'Shared moving-goal base, used by both workstreams.'],
        [link('SHARED_BASELINE.md',blob+'SHARED_BASELINE.md'),'Shared-baseline proposal merged in PR #5; file still explicitly says “not agreed yet.”'],
    ],[.38,.62],font=9.3,pad=6)
    statuses={'main':'Current integration branch; checked-out branch.',
        'shared-baseline':'Proposal merged by PR #5; branch retained.',
        'reach-step7':'Reach study merged by PR #4; retained historical branch.',
        'dynamic-reach':'Merged historical development line.',
        'dynamic-reach-b4':'Historical B4/diagnosis line; retained.',
        'dynamic-waypoints':'Retained historical branch; no claim of current activity.'}
    branch_rows=[]
    for branch in sorted(e['remote_branches'],key=lambda row:(row['name']!='main',row['name'])):
        branch_rows.append([link(branch['name'],REPO+'/tree/'+branch['name']),branch['sha'][:10],statuses[branch['name']]])
    p.table(['Remote branch','Tip','Interpretation'],branch_rows,[.25,.18,.57],font=8.4)
    p.box('Published code and local results are different snapshots',
          'The repository contains both workstreams. Five local continuation changes remain uncommitted: README.md, '
          'check_mixed_reachability.py, launch_mixed_training.ps1, test_mixed_goals.py and train.py. '
          'The --resume-model path is a local extension at this snapshot. The mixed checkpoints and results cited here are also local artifacts.',tone='amber',size=9.5)

    p.page('Technical setup and run commands',subtitle='Commands are reproduction templates; generating this PDF launched no training.',sources='S1, S3, S4')
    p.heading('Fresh Windows clone')
    p.code('git clone https://github.com/mgvillafane/Marlav_HighwayEnv.git\n'
           'cd Marlav_HighwayEnv\n'
           'git switch main\n'
           'py -3.13 -m venv task_wrapper/.venv\n'
           'task_wrapper/.venv/Scripts/python.exe -m pip install `\n'
           '  -r task_wrapper/requirements-training.txt',size=8.2)
    p.p('Recorded runtime: Python 3.13, highway-env 1.12.1, Gymnasium 1.4.0, Stable-Baselines3 2.9.2, '
        'PyTorch 2.15.0 and NumPy 2.5.4; CPU training. Linux/macOS: use python3.13 and bin/python '
        'for direct Python commands. The PowerShell launchers below are Windows-specific.',size=9.5)
    p.heading('A fresh 88-feature mixed-goal policy')
    p.code('task_wrapper/.venv/Scripts/python.exe -B -u -m task_wrapper.train `\n'
           '  --run-name mixed_scratch_repeat --from-scratch `\n'
           '  --config-from task_wrapper/models/ppo_pass_simple_scratch_seed7_1m_20261130.json `\n'
           '  --task-distribution task_wrapper/mixed_tasks.json `\n'
           '  --hyperparameters conservative --learning-rate 0.0001 `\n'
           '  --final-learning-rate 0.00003 --gamma 0.995 `\n'
           '  --timesteps 4000000 --num-envs 4 --rollout-steps 1000 `\n'
           '  --seed 7 --eval-episodes 100 --eval-every 250000 `\n'
           '  --holdout-episodes 300 --goal-type-eval-episodes 100',size=7.6)
    p.p('The source JSON supplies configuration only with --from-scratch. It does not load pretrained weights. '
        'This command is a proposed matched-control template, not a run whose result is reported here.',size=9.3)
    p.heading('Weight fine-tuning: published launcher behavior')
    p.code('& ./task_wrapper/launch_mixed_training.ps1 `\n'
           '  -RunName mixed_finetune_repeat -Timesteps 4000000',size=7.9)
    p.p('Requires ppo_random6_scratch_seed7_4m_best.zip and its JSON sidecar in task_wrapper/models/. '
        'Those source artifacts are local. This path transfers weights and starts fresh Adam.',size=9.1)
    p.heading('The actual continuation, using the local extension')
    p.code('& ./task_wrapper/launch_mixed_training.ps1 `\n'
           '  -RunName mixed_continue_repeat -Timesteps 3000000 -Resume `\n'
           '  -InitModel task_wrapper/models/ppo_mixed_static20_dynamic80_seed7_4m.zip `\n'
           '  -TensorboardPort 6027',size=7.9)
    p.p('Requires the local continuation code and the saved 4M checkpoint plus its JSON sidecar. '
        'Omitting -Resume uses weight transfer with a fresh optimizer; -Resume restores Adam state. '
        'Each run name must be new. Start live charts separately:',size=9.3)
    p.code('& ./task_wrapper/open_tensorboard.ps1 `\n'
           '  -RunName mixed_continue_repeat -Port 6027',size=7.6)

    p.page('Environment and task design',subtitle='Task Wrapper: three lanes, ego plus one constant-speed target; 10 decisions per second.',sources='S2, S3, S6, S7')
    p.scene(169)
    p.p('Candidate goal locations are illustrated together; the agent receives only the currently drawn task. '
        'Diagram is schematic. World and vehicle identities continue across task switches.',size=8.7,color=p.gray)
    p.table(['Task','Goal geometry / completion'],[
        ['FRONT / BACK','Target’s lane: +20 m / −15 m along the road.'],
        ['LEFT / RIGHT','Alongside the target, in its adjacent left/right lane.'],
        ['PASS LEFT / RIGHT','15–25 m lead in the chosen adjacent lane. Lane constraint starts at first entry.'],
        ['STATIC','A world-fixed point sampled 60–90 m ahead of ego in a uniformly chosen road lane.'],
    ],[.29,.71],font=9.1)
    p.bullets([
        'Each task draw: STATIC with probability .20; otherwise one of six dynamic tasks uniformly (.80/6 each). The ratio is per draw, not per timestep.',
        'Six completions define episode success. Each task gets 20 s; the episode cap is 120.1 s. A collision, missed deadline, target loss or route violation ends the episode.',
        'Ego starts at 20 m/s, with target speeds 5–25 m/s in 2.5 m/s steps. The target samples 12–18 m/s once per episode and stays in the middle lane.',
    ],size=9.7)
    p.box('Completion criteria',
          'Dynamic slot: |longitudinal error| &lt; 5 m, |lateral error| &lt; 1.8 m and speed error ≤ 2 m/s; '
          'collect 0.5 s of valid hold, with 0.3 s exit grace. PASS and STATIC complete on one valid 0.1 s decision; '
          'they do not require the dynamic-slot speed match.',size=9.3)
    p.p('PPO uses separate 256–256 actor/critic networks; 4 × 1,000 = 4,000 steps per rollout, batch 500, '
        '3 epochs, gamma .995, GAE .95, clip .1, target KL .01, entropy .01 and zero dropout. '
        'Learning rate is 1e-4→3e-5 in the initial mixed run, then 3e-5→1e-5 in continuation. '
        'Saved run metadata, rather than current module defaults, defines each trained model.',size=8.8,color=p.gray)

    p.page('Exact observation vector',subtitle='Zero-based half-open ranges [start, end); actual saved extractor order, not an inferred key order.',sources='S2, S3, S4')
    p.box('81 raw values → 88 extracted features',
          'Gymnasium returns a Dict of 13 arrays. CombinedExtractor concatenates keys in the order below. '
          'The int64 active_task_token has one raw value, replaced by an 8-number learned embedding: 81 − 1 + 8 = 88.')
    descriptions={
        'achieved_goal':'Ego position relative to episode origin.',
        'active_task_token':'Current task ID; embedded, never a future list.',
        'anchor':'Target relative position and velocity.',
        'desired_goal':'Goal position relative to episode origin.',
        'goal_delta':'Goal minus ego, scaled by position_scale.',
        'hold_progress':'min(1, valid hold steps / required steps).',
        'navigation':'16 maneuver guidance features; defined next.',
        'passing_route':'Left/right side indicators.',
        'slot':'FRONT, BACK, LEFT, RIGHT, STATIC one-hot.',
        'slot_error':'Local longitudinal, lateral and speed errors.',
        'task_budget':'Completed-task fraction; remaining time fraction.',
        'task_progress':'BACK, SIDE, PASS, FRONT, DONE, STATIC category.',
        'vehicles':'7 × 5 kinematics, flattened row-major.',
    }
    layout=[]
    for item in e['observation']['layout']:
        shape='×'.join(map(str,item['shape']))
        raw=item['raw_range'];encoded=item['encoded_range']
        layout.append([item['key'],shape,f'[{raw[0]},{raw[1]})',f'[{encoded[0]},{encoded[1]})',descriptions[item['key']]])
    p.table(['Key','Shape','Raw','Policy','Definition'],layout,[.26,.07,.12,.12,.43],font=7.7,pad=4.7)
    p.p('All arrays are float32 except the int64 task token. Goal/achieved/delta coordinates are unbounded; '
        'kinematics, anchor, slot_error and navigation are clipped to their declared ranges. '
        'Masks, one-hots, hold progress and budget fractions lie in [0,1].',size=9.4)
    p.p('Runtime audit: the final checkpoint produced a tensor of shape (1,88). Observation-space membership, '
        'STATIC encodings and a stationary world goal over five native decisions were checked while collecting evidence.',size=9.1,color=p.gray)
    p.p('Historical legacy-schema widths: 53 single-goal inputs; 69 with navigation; 73 for visit-sequence context; '
        '76 for strict passing-sequence context; 86 for online dynamic tasks; 88 after adding STATIC. '
        'The earlier Maneuver69 PDF describes the 69-feature stage.',size=9.0,color=p.gray)

    p.page('Observation geometry and task context',subtitle='Definitions use the straight-road lane frame and the saved mixed-goal configuration.',sources='S2, S3')
    p.heading('Position and kinematic coordinates')
    p.bullets([
        'Let p=(x,y) be ego position, g the active goal, and o=(ego x at episode reset, 0). '
        'achieved_goal=(p−o)/(200,12), desired_goal=(g−o)/(200,12), goal_delta=(g−p)/(200,12). '
        'The origin stays fixed across all six tasks.',
        'anchor = clip[(x_a−x)/200, (y_a−y)/12, (v_ax−v_x)/30, (v_ay−v_y)/10], to [−1,1].',
        'vehicles has rows [presence,x,y,vx,vy]. Row 0 is ego: x is clipped episode progress /200; '
        'y and velocities are ego’s absolute values scaled by 12,30,10. Other populated rows are relative to ego. '
        'Nearby rows are distance-sorted and absent rows are zero-padded. In the one-target scene, at most two rows are populated.',
        'slot_error = clip[e_s/10, e_y/4, (v_a−v_ego)/10]. e_s is goal minus ego along the goal lane; '
        'e_y is its signed lateral error. The STATIC speed-error entry is explicitly zero.',
    ],size=9.8)
    p.heading('Discrete task context')
    p.table(['Field','Exact order and values'],[
        ['slot (5)','[front, back, left, right, static]. PASS LEFT/RIGHT retain LEFT/RIGHT slot conditioning; the token disambiguates them.'],
        ['active_task_token','0=DONE, 1=FRONT, 2=BACK, 3=LEFT, 4=RIGHT, 5=PASS LEFT, 6=PASS RIGHT, 7=STATIC.'],
        ['task_progress (6)','[BACK, SIDE, PASS, FRONT, DONE, STATIC]. It is a current-goal category, not a future plan.'],
        ['passing_route (2)','[1,0] for LEFT/PASS LEFT; [0,1] for RIGHT/PASS RIGHT; [0,0] otherwise.'],
        ['task_budget (2)','[j/6, max(0,1−(t−t_start)/20)], where j tasks are complete. After final completion: [1,0].'],
    ],[.26,.74],font=9.0)
    p.p('At terminal success the token and task_progress indicate DONE; slot retains the last goal’s geometry. '
        'No future draws are exposed. The embedding table has shape (8,8), but only the current row contributes eight features.',size=9.3)

    p.page('Navigation vector: exact 16 features',subtitle='All 16 values are clipped to [−1,1]. Index i is policy feature 19+i.',sources='S2, S3')
    p.p('L_e, L_a, L_g and L_req are ego, anchor, goal and requested lane IDs (0,1,2). '
        'lead=s_ego−s_anchor; e_s is goal−ego longitudinal error; n_y is the navigation lateral error.',size=9.5)
    nav=[
        ('0','anchor_lane_minus_ego_lane','(L_a−L_e)/2'),
        ('1','goal_lane_minus_ego_lane','(L_g−L_e)/2'),
        ('2','requested_lane_minus_ego_lane','(L_req−L_e)/2'),
        ('3','requested_lane_lateral_error','(4 L_req−y_ego)/4 on this straight road'),
        ('4','anchor_gap','−lead/60'),
        ('5','anchor_minus_ego_speed','(v_a−v_ego)/10'),
        ('6','slot_longitudinal_error','e_s/60'),
        ('7','navigation_lateral_error','n_y/8'),
        ('8','preferred_minus_ego_speed','(v_pref−v_ego)/10'),
        ('9','preferred_speed','v_pref/25'),
        ('10','front_merge_fraction','clip((lead−10)/10,0,1), FRONT only; else 0'),
        ('11','front_pass_fraction','1−merge fraction, FRONT only; else 0'),
        ('12','front_merge_clearance','(lead−10)/60, FRONT only; else 0'),
        ('13','left_lane_available','1 if L_e&gt;0, else 0'),
        ('14','right_lane_available','1 if L_e&lt;2, else 0'),
        ('15','collision_risk','clip(1−TTC/5,0,1) for a closing car ahead in lateral collision range; else 0'),
    ]
    p.table(['i','Saved feature name','Formula'],nav,[.06,.46,.48],font=8.0,pad=4.5)
    p.p('Dynamic v_pref = clip(v_a + clip(0.25 e_s, −5, 5), 5,25). For STATIC it is v_a, '
        'which encourages traveling at the target’s pace but adds no speed-match requirement. '
        'Let m=clip((lead−10)/10,0,1), e_y=y_goal−y_ego and y_pass be the nearest legal adjacent passing-lane center. '
        'FRONT uses n_y=(1−m)(y_pass−y_ego)+m e_y; other tasks use n_y=e_y. PASS uses its selected adjacent lane.',size=9.1)
    p.p('TTC is bumper gap / positive closing speed. The collision-risk term is zero when the target is behind, '
        'not being approached, or laterally separated beyond the combined vehicle half-widths.',size=8.8,color=p.gray)

    p.page('STATIC one-hot and checkpoint decision',subtitle='Implemented decision; distinct from the broader, still-proposed team baseline.',sources='S3, S4, S6, S7, S12')
    p.heading('What changed in the observation')
    p.table(['Component','Dynamic-only checkpoint','Mixed-goal checkpoint'],[
        ['slot','4 entries: F,B,L,R','5 entries: F,B,L,R,STATIC'],
        ['task_progress','5 categories, DONE at index 4','6 categories; STATIC appended at index 5'],
        ['Token vocabulary','7 rows: DONE + six dynamic tasks','8 rows; STATIC appended as token 7'],
        ['Token feature dimension','8','8 (unchanged)'],
        ['Policy input width','86','88'],
    ],[.29,.34,.37],font=9.1,pad=7)
    p.code('STATIC observation:\n'
           'slot              = [0, 0, 0, 0, 1]\n'
           'task_progress     = [0, 0, 0, 0, 0, 1]\n'
           'active_task_token = [7]\n'
           'passing_route     = [0, 0]',size=9.2)
    p.bullets([
        '<b>Reason:</b> a fixed point must be distinguishable from a car-relative slot even if their current coordinates coincide. '
        'Appending entries preserves all old category indices.',
        '<b>86 → 88 transfer:</b> copy actor/critic input columns by feature key, zero new one-hot connections, '
        'copy all seven old embedding rows and initialize the new STATIC row. Initial dynamic action probabilities '
        'and value predictions are checked against the source; the transfer starts a fresh optimizer.',
        '<b>88 → 88 continuation:</b> native checkpoint loading retains the learned STATIC representation, '
        'policy, critic and Adam state; the recorded continuation restored 13 optimizer parameter states and PPO’s saved _n_updates=3000 counter.',
    ],size=9.8)
    p.box('STATIC is a fixed waypoint, not a frozen traffic vehicle',
          'Its world coordinates remain fixed until completion. The real traffic car keeps moving and remains an obstacle. '
          'Success is drive-through on the first valid decision, without stopping or a sustained hold. '
          'The fifth slot flag is the committed design; it is not a sixth slot or an extra future-goal vector.',size=9.4)

    p.page('Experiment map and comparison rules',subtitle='Keep single-goal, six-goal, zero-shot and training metrics separate.',sources='S5–S12')
    p.table(['Evidence family','Task / replication','Question answered'],[
        ['Reach 10b: frozen policy','One goal, 8 traffic cars; 8 training seeds × 500 episodes per condition.','What happens if a reach policy is scored with a stricter hold criterion, without learning?'],
        ['Reach 10c: adapted policies','Hold 1 s, uniform slot-first sampling; 8 paired training seeds, 500 test episodes each.','Which final-round initialization works better: hold-practice pipeline or a pretrained reach policy?'],
        ['Task Wrapper random','6 online dynamic tasks; one training seed, 4M scratch steps.','How well does the original random-task policy complete entire chains?'],
        ['Task Wrapper mixed','6 tasks, 20% STATIC; one seed, 4M transferred + 3M continued.','How does the implemented mixed policy behave and improve with more training?'],
    ],[.24,.39,.37],font=8.6,pad=7)
    p.heading('Pre-registered hold comparison')
    p.p('Reach 10c uses training seeds 7,10,13,16,19,22,25,28 and test seeds 80,000–80,499. '
        'Fine-tune wins only if the mean paired advantage is at least +10 percentage points, '
        'p &lt; .05 and at least 6/8 seeds favor it. The reverse rule defines a loss; otherwise the result is inconclusive.',size=9.8)
    p.heading('What is not isolated by the historical mixed run')
    p.table(['Factor','Random-task scratch → mixed fine-tune'],[
        ['Initialization / budget','Random weights → checkpoint with 3.528M previous steps, then additional 4M and 3M.'],
        ['Observation / goal mixture','86 → 88 features; 0% → 20% STATIC.'],
        ['Learning rate / discount','3e-5→1e-5, gamma .99 → 1e-4→3e-5, gamma .995 for initial mixed adaptation.'],
        ['Evaluation distributions','Dynamic-only chains and mixed chains are different tests.'],
    ],[.3,.7],font=9.0)
    p.box('Attribution boundary',
          'These changes form a useful engineering progression. They do not establish the causal effect of static goals, '
          'the extra one-hot entries, gamma, or fine-tuning individually. The matched controls in the ablation-planning section are proposed.',tone='amber',size=9.7)

    p.page('Hold time: frozen-policy sensitivity',subtitle='Evaluation-only ablation: same weights, progressively stricter success criterion.',sources='S8')
    p.figure(f['hold_sensitivity'])
    p.table(['Required hold','Success','Crash','Timeout'],[
        [f'{hold_time:g} s',pct(r['conditions'][key]['ppo']['success_rate'],2),
         pct(r['conditions'][key]['ppo']['crash_rate'],2),pct(r['conditions'][key]['ppo']['timeout_rate'],2)]
        for key,hold_time in [('control',.1),('hold05',.5),('hold10',1),('hold20',2)]
    ],[.25,.25,.25,.25],font=9.4,pad=7)
    p.bullets([
        'Reaching a slot briefly can conceal a high closing speed. In the saved reach-policy control, '
        'median entry speed is about 12.2 m/s faster than the anchor; a stricter hold exposes overshoot.',
        'At 1 s, adding 0.3 s grace yields 18.75% and masking hold_progress yields 18.58%, '
        'against 18.33% without those changes. Neither diagnostic restores the old reach performance.',
        'This measures criterion sensitivity, not learnability. The next experiment trains on the hold task.',
    ],size=9.5)
    p.p('All four plotted conditions use anchor-first sampling and seeds 60,000–60,499. '
        'The later 10c zero-shot result uses uniform slot-first sampling and a fresh 80,000 test range, '
        'so its 21.98% is a separate baseline. Error bars here are pooled episode-level Wilson intervals.',size=9.0,color=p.gray)

    p.page('Hold learning: scratch and fine-tune',subtitle='Actual training curves; each point is a whole 200k-transition window, averaged equally over eight seeds.',sources='S9, S10')
    p.figure(f['hold_learning'])
    p.timeline(132)
    p.p('<b>Final-round comparison:</b> both arms train for nominally 2M steps on exactly the same full hold task. '
        'They differ in the starting policy. The scratch pipeline reaches that round after 4M hold-practice steps; '
        'the fine-tune starts from a 6M reach policy. Total nominal exposure is 6M versus 8M.',size=9.6)
    p.p('Fine-tune starts lower: 52.73% versus 87.16% training success in the first 200k final-round steps. '
        'It is approximately level by 800k. The initial deficit is consistent with adapting a fly-through habit; '
        'it is not evidence that an untrained scratch network learns the full task immediately.',size=9.6)
    p.p('Shading is a 95% t interval across training-seed means, not a held-out test interval. '
        'Saved PPO runs can exceed the nominal 2M budget slightly (e.g. 2,000,640); the trailing partial window is excluded.',size=8.8,color=p.gray)

    p.page('Scratch vs. fine-tune: final test',subtitle='One held slot per episode; final models; 8 paired training seeds × 500 test episodes.',sources='S9, S10')
    p.figure(f['hold_endpoints'])
    p.table(['Policy','Successes / attempts','Success','Crash','Timeout'],[
        [label,str(h['policies'][key]['successes'])+'/'+str(h['policies'][key]['episodes']),
         pct(h['policies'][key]['success_rate'],2),pct(h['policies'][key]['crash_rate'],2),pct(h['policies'][key]['timeout_rate'],2)]
        for label,key in [('Reach zero-shot','zero_shot'),('Scratch pipeline','scratch'),('Fine-tune','finetune')]
    ],[.26,.25,.17,.16,.16],font=9.0,pad=6)
    p.box('Supported conclusion: hold is learnable; the initialization winner is unresolved',
          'Both trained arms greatly outperform the 21.98% zero-shot policy. Fine-tune exceeds scratch by 3.75 points, '
          'but the paired interval crosses zero (−6.44 to +13.94 pp), p=.413, and the +10 pp pre-registered bar is not met. '
          'Six of eight seeds favor fine-tuning; seed 16 reverses strongly and remains in the analysis.',tone='amber',size=9.6)
    p.p('Dots are individual training seeds and connecting lines are paired seeds. A new Adam optimizer is used for each '
        'reach-study round; this is weight fine-tuning, unlike the Task Wrapper’s later optimizer-preserving continuation. '
        'This comparison is not equal-total-compute.',size=9.0,color=p.gray)

    p.page('Mixed-goal learning curves: 7M steps',subtitle='One training seed. Solid markers are 100 reused monitoring episodes; pale lines are stochastic training bins.',sources='S6, S7')
    p.figure(f['mixed_learning'])
    p.p('The x axis counts mixed-goal training only. The starting checkpoint already had 3.528M dynamic-task steps. '
        'The vertical line at 4M is native continuation: actor, critic, embedding and optimizer are retained. '
        'Learning rate declines from 1e-4 to 3e-5 in the first phase, then 3e-5 to 1e-5 in the continuation.',size=9.3)
    p.p('Static and dynamic task rates are conditional on the tasks actually drawn; they are not all-six episode success. '
        'Monitoring curves select checkpoints and are not an independent test. The final monitoring success is 54% at 4M '
        'and 49% at 7M, while the saved 300-episode mixed test moves in the other direction.',size=9.3)
    p.box('Remaining failure mode',
          f'The final 7M mixed test has {pct(s7["collision_rate"])} collisions and {pct(s7["timeout_rate"])} timeouts. '
          'Most unsuccessful episodes therefore end in collision. A high per-task completion rate does not guarantee six consecutive successes.',size=9.4)

    p.page('Static/dynamic test outcomes',subtitle='Same final-policy protocol at 4M and 7M; the test seed ranges were reused for the continuation.',sources='S6, S7')
    p.figure(f['mixed_endpoints'])
    outcome_rows=[]
    for key,name in [('mixed','20/80 mixed (300)'),('static','Static only (100)'),('dynamic','Dynamic only (100)')]:
        a=m4['evaluations']['holdout_'+key]['summary']['overall']
        b=m7['evaluations']['holdout_'+key]['summary']['overall']
        outcome_rows.append([name,pct(a['success_rate'],2),pct(b['success_rate'],2),f'{100*(b["success_rate"]-a["success_rate"]):+.2f} pp'])
    p.table(['Six-task test','4M success','7M success','Change'],outcome_rows,[.37,.21,.21,.21],font=9.4,pad=7)
    p.p(f'Mean completed tasks in mixed episodes: {s4["average_completed_tasks"]:.2f} → {s7["average_completed_tasks"]:.2f} of six. '
        f'The +{e["mixed_7m_vs_4m"]["success_change_pp"]:.2f} pp mixed success change is descriptive: '
        'there is only one trained seed, and these test ranges were already seen before the continuation.',size=9.6)
    gs=m7['evaluations']['holdout_mixed']['goal_type_summary']
    p.p(f'Within the 7M mixed test, STATIC completes {pct(gs["static"]["success_rate"],2)} of {gs["static"]["attempts"]} draws; '
        f'dynamic tasks complete {pct(gs["dynamic"]["success_rate"],2)} of {gs["dynamic"]["attempts"]}. '
        'These attempt-level rates differ from the 40% static-only and 58% dynamic-only all-six results.',size=9.6)
    p.box('A diagnostic evaluation is not a training-mixture ablation',
          'Setting the evaluation mixture to all-static or all-dynamic probes a trained policy. '
          'It does not show whether training with 20% static goals improved dynamic performance over an otherwise identical 0% static control.',tone='amber',size=9.3)

    p.page('Ablation reasoning and next controls',subtitle='Proposed experiments on the same 88-feature Task Wrapper. No new runs are claimed.',sources='S3, S8–S12')
    p.table(['Question','Change only','Hold fixed / report'],[
        ['Does hold improve stable arrival?','Dynamic-slot hold: 0.1, 0.5, 1.0 s. Keep PASS/STATIC completion rules.','Same geometry, mixture, source initialization, optimizer policy, budget, PPO and reward rates. Report criterion sensitivity separately from retrained success.'],
        ['Does 20% static training help?','Training static_probability: 0 vs .20.','Keep all 88 inputs, eight token rows and the same initialization in both arms. Equal total steps; show dynamic and static test performance, all-six outcomes and collisions.'],
        ['Does pretraining help?','Random weights vs one declared pretrained source.','Same 88-feature target task, adaptation budget, LR/gamma and fresh Adam in both arms. Report all source steps and total compute as well as adaptation steps.'],
    ],[.25,.28,.47],font=8.6,pad=7)
    p.heading('Why these controls matter')
    p.bullets([
        '<b>Hold:</b> it changes what counts as completion and activates hold_progress. The source policy can overshoot even when it reaches the slot. '
        'Training curves should therefore accompany zero-shot sensitivity and final evaluation.',
        '<b>Static mix:</b> retain the STATIC flags even in the 0% control so feature width is not a second variable. '
        'A fixed point still has real moving traffic; it is not implemented by setting the traffic speed to zero.',
        '<b>Initialization:</b> an optimizer-preserving continuation answers “does more training help?” '
        'It is different from a scratch-versus-fine-tune ablation with fresh optimizers.',
    ],size=9.5)
    p.heading('Evaluation proposal')
    p.p('Use five paired training seeds per arm (three only if compute is explicitly constrained). '
        'Keep the 100 monitoring seeds for checkpoint selection. Register an unspent final-test range before evaluation; '
        'use it once for the planned comparison. Report individual seeds and a paired 95% interval. '
        'Record the single changed factor and its control run in metadata. These remain proposals in SHARED_BASELINE.md.',size=9.5)
    p.box('Reach-study lesson that motivates the sequential baseline',
          'The reach study found all 500 tested single goals and about 97% of later chained goals feasible. '
          'Its chain failures persisted on feasible goals. Strong single-goal hold performance is therefore insufficient; '
          'training must cover the states created by task switches.',size=9.4)

    p.page('Reproducibility and evidence limits',subtitle='What was checked for this PDF, and what the available experiments can establish.',sources='S1–S12')
    p.heading('Audit performed')
    p.bullets([
        'Verified six GitHub branch tips and matched main to local commit '+head[:12]+'. No repository change or training was launched for this document.',
        'Loaded the actual final mixed-goal checkpoint and verified its Dict layout, 81 raw values, 88-feature tensor, STATIC one-hots and stationary goal coordinates.',
        'Read and hashed 32 hold-run sidecars and episode CSVs; recomputed the ten final-round windows and matched them to holdtest.json.',
        'Checked mixed final-test summary rates against the raw episode CSVs. The 4M/7M mixed episode seeds match; 23 previous failures become successes and 7 previous successes become failures.',
    ],size=10)
    p.heading('Seed ranges and metrics')
    p.table(['Use','Seeds / replication','Interpretation'],[
        ['Task monitoring','10,000–10,099, reused','Checkpoint selection; never a fresh final test.'],
        ['Random-only independent test','20,000–20,299; one trained seed','Final 14.67%; monitoring-selected 10.33%.'],
        ['Mixed final tests','30,000–30,299; one trained seed','Used at 4M and reused at 7M.'],
        ['Static/dynamic diagnostics','31,000–31,099; one trained seed','Used for each pure-goal diagnostic and reused at 7M.'],
        ['Reach 10b sensitivity','60,000–60,499 × 8 trained seeds','Deliberate reuse to reproduce the earlier reach control.'],
        ['Reach 10c final test','80,000–80,499 × 8 trained seeds','Pre-registered fresh test for that study.'],
    ],[.31,.34,.35],font=8.7,pad=6)
    p.box('Limits and current design status',
          'Single-goal reach success and six-task success answer different questions. The current static-mix history is one seed '
          'and changes several factors; it is not causal evidence for static-goal regularization. The reach fine-tune comparison '
          'is not equal-total-compute. The final continuation tests reuse prior ranges. The shared-baseline document is merged '
          'but remains explicitly proposed. These distinctions are retained in the draft slides.',tone='amber',size=9.5)
    p.p('Known repository note: SHARED_BASELINE.md records two older DynamicGoalTests failures (scripted five-second FRONT hold '
        'and a shaping telescoping check). This PDF does not claim to have repaired them or rerun the complete test suite. '
        'The earlier pull verification passed six targeted compatibility tests.',size=8.9,color=p.gray)

    p.page('Source index: code and repository',subtitle='Source IDs appear on reference and draft-slide pages. Click the linked filenames.',sources='S1–S4, S12')
    sources=[
        ('S1','Repository and branches',link('GitHub repository',REPO)+'; branch tips in evidence.json. Main '+head+'. '
         'Legacy remote alias was verified through Git.'),
        ('S2','Base observation / navigation',
         '<br/>'.join(link(path,blob+path) for path in ['baseline_waypoint/environment.py','baseline_dynamic_waypoint/environment.py',
                                                     'baseline_dynamic_waypoint/maneuver_guidance.py','baseline_DQN/fast_observation.py'])),
        ('S3','Task distribution and STATIC',
         '<br/>'.join(link(path,blob+path) for path in ['task_wrapper/task_distribution.py','task_wrapper/mixed_goals.py','task_wrapper/mixed_tasks.json'])),
        ('S4','Transfer, training and setup',
         '<br/>'.join(link(path,blob+path) for path in ['task_wrapper/transfer.py','task_wrapper/train.py','task_wrapper/requirements-training.txt'])+
         '<br/>The local train.py and launcher additionally implement native --resume-model; those local versions are hashed in evidence.json.'),
        ('S12','Shared-baseline proposal',link('SHARED_BASELINE.md',blob+'SHARED_BASELINE.md')+
         '<br/>Status as written: proposed, not agreed yet. Branching, five-seed and metadata proposals are identified as proposals in this PDF.'),
    ]
    for code,title,text in sources:
        p.heading(code+'  '+title);p.p(text,size=9.2,gap=14)
    p.p('Snapshot provenance: '+DATE+'; GitHub content at '+head[:12]+'; five local continuation changes are listed '
        'and hashed in evidence.json. The builder and evidence file sit beside this PDF.',size=9.0,color=p.gray)

    p.page('Source index: experiments and curves',subtitle='Tracked reach evidence is linked to GitHub; Task Wrapper results are local saved artifacts.',sources='S5–S11')
    local_sources=[
        ('S5','Random-task scratch',f'task_wrapper/results/{RUNS["random"]}/',
         'run.json; evaluation*.json; training_episodes.csv; independent_20261203/comparison.json.'),
        ('S6','Initial mixed-goal run',f'task_wrapper/results/{RUNS["mixed4"]}/',
         'run.json; evaluation*.json; holdout_mixed/static/dynamic.json and episode CSVs; training_episodes.csv.'),
        ('S7','Native 3M continuation',f'task_wrapper/results/{RUNS["mixed7"]}/',
         'Same artifacts as S6; initialization records optimizer_reset=false, 13 parameter states and restored PPO _n_updates=3000.'),
    ]
    for code,title,path,text in local_sources:
        p.heading(code+'  '+title);p.p(escape(path)+'<br/>'+text,size=8.8,gap=12)
    for code,title,paths in [
        ('S8','Frozen-policy hold sensitivity',['baseline_dynamic_reach/results/step10/rescore.json','baseline_dynamic_reach/rescore.py']),
        ('S9','Paired hold test',['baseline_dynamic_reach/results/step10/holdtest.json','baseline_dynamic_reach/holdtest.py']),
        ('S10','Training curves and design',['baseline_dynamic_reach/config.py','baseline_dynamic_reach/EXPERIMENT_NOTES.md']),
        ('S11','Feasibility labels',['baseline_dynamic_reach/results/step10/feasibility/summary.json','baseline_dynamic_reach/feasibility_10c.py']),
    ]:
        p.heading(code+'  '+title)
        p.p('<br/>'.join(link(path,blob+path) for path in paths),size=8.8,gap=12)
    p.p('S10 also uses all 32 h10 run.json / training_episodes.csv pairs under baseline_dynamic_reach/results/. '
        'The complete list, content hashes, normalized curve points, test summaries and runtime observation audit are in evidence.json.',size=9.0)


def write_slides(p,e,f):
    h=e['reach']['holdtest']
    m7=e['task_runs']['mixed7']['evaluations']['holdout_mixed']['summary']['overall']

    p.page('Technical Setup & Core Experiments','DRAFT SLIDES  |  01 / 12',slide=True,sources='S1, S3, S7, S9')
    p.p('One policy, one active task, six continuous goal completions.',size=24,leading=31,bold=True,gap=20)
    p.table(['System','Experiments'],[
        ['Three lanes; ego + one target<br/>20% fixed / 80% moving goals',
         'Hold-time sensitivity and learning<br/>Scratch vs. pretrained initialization'],
        ['81 raw observation values → 88 policy features',
         '7M mixed-goal learning history<br/>Separate single-goal reach evidence'],
    ],[1,1],font=17,pad=13)
    p.box('Presentation scope',
          'Explain the implemented environment, identify the tested claims, and show the next matched controls. '
          'The 54.67% six-task result and the 89.30% single-goal result use different environments.',size=15)

    p.page('Repository, runtime and control loop','DRAFT SLIDES  |  02 / 12',slide=True,sources='S1–S4, S12')
    p.bullets([
        '<b>Repository:</b> mgvillafane/Marlav_HighwayEnv; integration branch main.',
        '<b>Current code:</b> task_wrapper/ on shared DynamicGoalHighwayEnv; reach study retained as historical evidence.',
        '<b>Runtime:</b> Python 3.13 + highway-env + Gymnasium + PPO; four CPU environments.',
    ],size=16,gap=10)
    p.box('10 Hz policy loop',
          'Simulator state → Dict observation → task embedding + flattening → 88 features → '
          '256–256 actor / critic → LEFT, IDLE, RIGHT, FASTER or SLOWER.',size=17)
    p.code('task_wrapper/.venv/Scripts/python.exe -B -u -m task_wrapper.train\n'
           '  --run-name <new_name> --task-distribution task_wrapper/mixed_tasks.json ...',size=10)
    p.p('Narration: point to the full setup commands in the reference section. Native optimizer continuation '
        'is currently a local extension; the broader shared-baseline process is still a proposal.',size=12,color=p.gray)

    p.page('Environment: dynamic slots and fixed goals','DRAFT SLIDES  |  03 / 12',slide=True,sources='S2, S3')
    p.scene(177)
    p.bullets([
        '<b>Six tasks per episode:</b> FRONT, BACK, LEFT, RIGHT, PASS LEFT, PASS RIGHT; STATIC in 20% of online draws.',
        '<b>Moving slots:</b> 0.5 s hold with speed matching; PASS needs a 15–25 m lead in its chosen lane.',
        '<b>Fixed point:</b> sample 60–90 m ahead; drive through. Every task has 20 s; the road and cars continue across switches.',
    ],size=15,gap=8)

    p.page('Observation design: 81 values become 88','DRAFT SLIDES  |  04 / 12',slide=True,sources='S2–S4')
    p.table(['Feature family','Policy features'],[
        ['Vehicles + navigation','35 + 16'],
        ['Goal/anchor coordinates + slot/hold/error + task context','10 + 9 + 10'],
        ['Current task token → learned embedding','1 raw integer → 8 features'],
    ],[.75,.25],font=16,pad=10)
    p.box('STATIC decision: append, preserve, verify',
          'slot = [front, back, left, right, static]; STATIC is [0,0,0,0,1]. '
          'The existing task categories stay at their old indices. Dynamic-only 86 → mixed 88: '
          'map old columns, zero new one-hot connections and retain old embedding rows.',size=15)
    p.p('Only the current task is observed. No future task list. Exact indices, scales and all 16 navigation features '
        'are in the technical reference.',size=13,color=p.gray)

    p.page('Hold time exposes fly-through behavior','DRAFT SLIDES  |  05 / 12',slide=True,sources='S8')
    p.figure(f['hold_sensitivity'],height=291)
    p.p('Frozen policies enter about 12 m/s faster than the anchor. A stricter hold criterion reveals overshoot; '
        'this is an evaluation sensitivity curve, not a learning curve.',size=14,gap=5)

    p.page('Scratch vs. fine-tune: what is controlled?','DRAFT SLIDES  |  06 / 12',slide=True,sources='S9, S10')
    p.timeline(145)
    p.bullets([
        '<b>Same final round:</b> 2M nominal full-task steps; hold 1 s; uniform slot sampling; same reward, PPO and 256-wide networks.',
        '<b>Different initialization:</b> 4M hold practice before scratch’s final round, versus 6M reach pretraining before fine-tuning.',
        '<b>Eight paired training seeds.</b> Fresh Adam per round. The comparison isolates final-round starting weights, '
        'but total compute is 6M versus 8M nominal steps.',
    ],size=15,gap=9)

    p.page('Learning curves: adaptation takes time','DRAFT SLIDES  |  07 / 12',slide=True,sources='S9, S10')
    p.figure(f['hold_learning'],height=302)
    p.p('Fine-tune starts at 52.73%; the scratch pipeline starts at 87.16% after earlier hold practice. '
        'The curves are close by 800k steps. Training success is not final-test success.',size=14,gap=5)

    p.page('Final hold test: both learn; winner unresolved','DRAFT SLIDES  |  08 / 12',slide=True,sources='S9, S10')
    p.figure(f['hold_endpoints'],height=297)
    p.p('<b>89.30% fine-tune vs. 85.55% scratch.</b> Paired +3.75 pp, 95% CI −6.44 to +13.94, p=.413. '
        'The pre-registered superiority bar is not met.',size=14,gap=5)

    p.page('Static goals: implementation and hypothesis','DRAFT SLIDES  |  09 / 12',slide=True,sources='S3, S6, S7, S12')
    p.table(['Implemented','Controlled test still needed'],[
        ['20% fixed points + 80% dynamic draws','0% vs. 20% static training, with identical 88-feature schema.'],
        ['Fixed world coordinates; moving traffic remains','Same initialization, optimizer rule, LR/gamma, steps and paired seeds.'],
        ['One-hot STATIC flag + token + category','Score mixed, static and dynamic goals; retain all-six episode outcomes.'],
    ],[1,1],font=14,pad=10)
    p.box('Hypothesis',
          'Static goals may broaden positional control and reduce reliance on chasing a moving car. '
          'The existing history tests whether the implemented mixture is learnable; it does not isolate this mechanism.',size=15)
    p.p('Narration: the initial mixed run also changed initialization, feature width, learning rate and gamma. '
        'An all-static evaluation is a diagnostic, not a static-training ablation.',size=13,color=p.gray)

    p.page('Mixed-goal learning: 4M + 3M continuation','DRAFT SLIDES  |  10 / 12',slide=True,sources='S6, S7')
    p.figure(f['mixed_slide'],height=275)
    p.p('Single training seed; 100 reused monitoring episodes. At 4M, native continuation preserves policy and Adam state. '
        'There are also 3.528M prior dynamic-task steps outside this x axis. Per-task completion differs from all-six success.',size=14,gap=5)

    p.page('Final tests after 7M mixed-goal steps','DRAFT SLIDES  |  11 / 12',slide=True,sources='S6, S7')
    p.figure(f['mixed_endpoints'],height=292)
    p.p(f'<b>{pct(m7["success_rate"],2)} mixed all-six success</b>; 40% static-only and 58% dynamic-only. '
        'Mixed collisions remain 41%. These are one-seed results on ranges reused after continuation.',size=14,gap=5)

    p.page('What we can claim, and what comes next','DRAFT SLIDES  |  12 / 12',slide=True,sources='S3, S6–S12')
    p.table(['Supported by the saved evidence','Next matched controls'],[
        ['The STATIC flag and 88-feature observation work; the mixed policy learns continuous six-task episodes.',
         'Compare 0% and 20% static training with the same schema and initialization.'],
        ['A one-second hold is learnable. Fine-tune vs. scratch is inconclusive across eight seeds.',
         'Replicate scratch/fine-tune on the common sequential baseline and report pretraining cost.'],
        ['High single-goal success does not ensure reliable task switching.',
         'Train and test on switch states; label feasibility per test task.'],
    ],[1,1],font=14,pad=10)
    p.box('Evaluation discipline',
          'One changed factor per comparison. Five paired training seeds where feasible. Monitoring for selection; '
          'an unspent, registered test range for the final comparison. Report collisions, timeouts and individual seeds.',size=15)
    p.p('Team process note: SHARED_BASELINE.md proposes this common workflow; its recorded approval status is still pending.',size=12,color=p.gray)


def build_pdf(evidence):
    dependency_folder=os.environ.get('CAPSTONE_PDF_DEPS')
    if dependency_folder:sys.path.insert(0,dependency_folder)
    figures=make_figures(evidence)
    pdf=PDFDocument(OUT/'Technical_Setup_Core_Experiments.pdf',evidence)
    write_reference(pdf,evidence,figures)
    write_slides(pdf,evidence,figures)
    pdf.finish()
    manifest={'file':'Technical_Setup_Core_Experiments.pdf','pages':pdf.pages,
              'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'evidence_sha256':hashlib.sha256((OUT/'evidence.json').read_bytes()).hexdigest(),
              'sha256':hashlib.sha256((OUT/'Technical_Setup_Core_Experiments.pdf').read_bytes()).hexdigest()}
    (OUT/'pdf_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(f'PDF built: {len(pdf.pages)} pages, {((OUT/manifest["file"]).stat().st_size/1e6):.2f} MB',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect-only', action='store_true')
    parser.add_argument('--reuse-evidence', action='store_true')
    args = parser.parse_args()
    evidence = read_json(OUT/'evidence.json') if args.reuse_evidence else collect()
    if not args.collect_only:
        build_pdf(evidence)


if __name__ == '__main__':
    main()
