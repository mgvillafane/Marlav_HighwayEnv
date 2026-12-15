"""Test the 1M-decision comparison models: random or fixed start; 3, 5 or 8 cars in training; no risk penalty, no
violation penalty, no hand-made route and speed hints in the inputs, or a speed-based personal space as the risk term.
Also the reward checks: the six-task reward / 50 (`pilot_old_weights`), both rewards at the original x50 scale, the old
timeout or the old progress and inside weights alone, two tuning pilots, and seeds 8 and 9 with and without the rule term.

    python -B -m traffic_tasks.ablations --workers 6

Same settings, seed 7 (unless named) and 1M decisions for every model; `pilot_tuned` is the normal setup (3-8 cars, random start).
Each is driven on the same 150 scenarios per test, stopped after 10 tasks, with top-choice and with sampled actions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from traffic_tasks.evaluate import evaluate


RESULTS = Path(__file__).with_name('results')
FIXED_START = {'fixed_start': 0}
TESTS = {'random_start': None, 'fixed_start': FIXED_START, 'cars3': {'cars': [3, 3]}, 'cars5': {'cars': [5, 5]},
         'cars8': {'cars': [8, 8]}}
PLAN = {'pilot_tuned': ('random_start', 'fixed_start', 'cars3', 'cars5', 'cars8'),
        'ablation_fixed_start': ('random_start', 'fixed_start'),
        'ablation_cars3': ('random_start', 'cars3', 'cars5', 'cars8'),
        'ablation_cars5': ('random_start', 'cars3', 'cars5', 'cars8'),
        'ablation_cars8': ('random_start', 'cars3', 'cars5', 'cars8'),
        'ablation_no_risk': ('random_start',), 'ablation_no_violation': ('random_start',),
        'ablation_no_guidance': ('random_start',), 'ablation_personal_space': ('random_start',)}
PLAN.update(dict.fromkeys(('pilot_old_weights', 'pilot_progress2', 'pilot_crash2', 'scale_old_x50', 'scale_new_x50',
                           'term_timeout_old', 'term_shaping_old', 'seed8_all_terms', 'seed8_no_rule',
                           'seed9_all_terms', 'seed9_no_rule'), ('random_start',)))


def test_model(name, test, mode):
    torch.set_num_threads(1)
    set_random_seed(11000)
    model = PPO.load(RESULTS / name / 'final.zip', device='cpu')
    # A model trained without the hints is also tested without them: they are inputs, not traffic.
    trained = json.loads((RESULTS / name / 'run.json').read_text(encoding='utf-8'))['environment']['goal_config']
    hidden = {'hide_guidance': True} if trained['traffic_scenario'].get('hide_guidance') else {}
    scenario = {**(TESTS[test] or {}), **hidden} or None
    result = evaluate(model, episodes=150, seed=11000, max_tasks=10, deterministic=mode == 'top_choice', scenario=scenario)
    return result['summary']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    path = RESULTS / 'ablations.json'
    results = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    todo = [(name, test, mode) for name, tests in PLAN.items() if (RESULTS / name / 'final.zip').exists()
            for test in tests for mode in ('top_choice', 'sampled') if mode not in results.get(name, {}).get(test, {})]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(test_model, *job): job for job in todo}
        for job in as_completed(jobs):
            name, test, mode = jobs[job]
            results.setdefault(name, {}).setdefault(test, {})[mode] = job.result()
            path.write_text(json.dumps(results, indent=1) + '\n', encoding='utf-8')
            print(name, test, mode, json.dumps(job.result()), flush=True)


if __name__ == '__main__':
    main()
