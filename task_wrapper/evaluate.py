"""Deterministic paired sequence evaluation; raw episodes and full stage events are retained."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np

from task_wrapper.experiment import make_sequence_env


def summarize(rows):
    def group(selected):
        n = len(selected)
        if not n:
            return {"episodes": 0}
        return {
            "episodes": n,
            **{key + "_rate": sum(row[key] for row in selected) / n
               for key in ("success", "collision", "timeout", "anchor_lost", "route_violation")},
            "back_completion_rate": sum(row.get('back_completed', row['completed_tasks'] >= 1) for row in selected) / n,
            "side_completion_rate": sum(row.get('side_completed', row['completed_tasks'] >= 2) for row in selected) / n,
            "pass_completion_rate": sum(row.get('pass_completed', row['task_count'] == 4 and row['completed_tasks'] >= 3) for row in selected) / n,
            "front_completion_rate": sum(row.get('front_completed', row['success']) for row in selected) / n,
            "average_reward": float(np.mean([row["reward"] for row in selected])),
            "average_completed_tasks": float(np.mean([row["completed_tasks"] for row in selected])),
            "average_success_seconds": float(np.mean([row["elapsed_seconds"] for row in selected if row["success"]]))
            if any(row["success"] for row in selected) else None,
        }
    return {"overall": group(rows), **{side: group([row for row in rows if row["side"] == side])
                                      for side in ("left", "right")}}


def evaluate(model, configuration, directory, *, episodes=100, seed=10000, prefix="evaluation", progress_every=0):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows, events, attempts = [], [], []
    random_tasks = bool(configuration['goal_config'].get('task_distribution'))
    if configuration['goal_config'].get('task_distribution', {}).get('practice_starts'):
        # Practice starts are a training device: monitoring and tests always use the natural start.
        configuration = deepcopy(configuration)
        del configuration['goal_config']['task_distribution']['practice_starts']
    env = make_sequence_env(configuration)
    try:
        for index in range(episodes):
            side = 'mixed' if random_tasks else ("left", "right")[index % 2]
            obs, initial = env.reset(seed=seed + index, options=None if random_tasks else {"passing_side": side})
            ego, anchor = env.base.highway.vehicle, env.base.anchor
            start = {"ego_lane": int(ego.lane_index[2]), "anchor_lane": int(anchor.lane_index[2]),
                     "anchor_speed": float(anchor.speed), "anchor_gap": float(anchor.position[0] - ego.position[0])}
            reward_sum, steps, done = 0.0, 0, False
            while not done:
                action = int(model.predict(obs, deterministic=True)[0])
                obs, reward, terminated, truncated, info = env.step(action)
                reward_sum += reward
                steps += 1
                done = terminated or truncated
            assert sum(int(info.get(key, False)) for key in
                       ("is_success", "is_collision", "is_timeout", "is_anchor_lost", "is_route_violation")) == 1
            assert abs(reward_sum - sum(info["episode_reward_components"].values())) < 1e-6
            rows.append({"seed": seed + index, "side": side, **start,
                         'task_timeout': int(info.get('is_task_timeout', False)),
                         'failed_task': info.get('task_kind') if not info['is_success'] else '',
                         'back_completed': int(any(event['slot'] == 'back' for event in info['task_history'])),
                         'side_completed': int(any(event['slot'] in ('left', 'right') for event in info['task_history'])),
                         'pass_completed': int(any(event['slot'].startswith('pass_') for event in info['task_history'])),
                         'front_completed': int(any(event['slot'] == 'front' for event in info['task_history'])),
                         "success": int(info["is_success"]), "collision": int(info["is_collision"]),
                         "timeout": int(info["is_timeout"]), "anchor_lost": int(info["is_anchor_lost"]),
                         "route_violation": int(info.get("is_route_violation", False)), "task_count": info["task_count"],
                         "completed_tasks": info["completed_tasks"], "steps": steps,
                         "elapsed_seconds": info["elapsed_time"], "reward": reward_sum})
            events.append({"seed": seed + index, "side": side, "events": info["task_history"]})
            if random_tasks:
                events[-1]['sampled_tasks'] = info['sampled_tasks']
                completed = {event['task_index']: event for event in info['task_history']}
                for draw in info['sampled_tasks']:
                    event = completed.get(draw['task_index'])
                    attempts.append({**draw, 'seed': seed + index, 'success': event is not None,
                                     'task_seconds': event['task_seconds'] if event else info['task_elapsed_seconds'],
                                     'timeout': bool(not event and info.get('is_task_timeout')),
                                     'collision': bool(not event and info['is_collision']),
                                     'route_violation': bool(not event and info.get('is_route_violation'))})
            if progress_every and (index + 1) % progress_every == 0:
                print(f'{prefix}: {index + 1}/{episodes} episodes; '
                      f'{sum(row["success"] for row in rows) / len(rows):.1%} episode success; '
                      f'{np.mean([row["completed_tasks"] for row in rows]):.2f} tasks completed on average', flush=True)
    finally:
        env.close()
    result = {"first_seed": seed, "episodes": episodes, "balanced_explicit_sides": not random_tasks,
              "deterministic": True, "summary": summarize(rows)}
    if random_tasks:
        from task_wrapper.task_distribution import TASKS
        result['task_sampling'] = configuration['goal_config']['task_distribution']
        result['task_summary'] = {}
        tasks = (*TASKS, 'static') if 'static_probability' in result['task_sampling'] else TASKS
        for task in tasks:
            selected = [attempt for attempt in attempts if attempt['slot'] == task]
            result['task_summary'][task] = {'attempts': len(selected),
                **{key + '_rate': float(np.mean([attempt[key] for attempt in selected])) if selected else None
                   for key in ('success', 'timeout', 'collision', 'route_violation')},
                'average_seconds': float(np.mean([attempt['task_seconds'] for attempt in selected])) if selected else None}
        if 'static_probability' in result['task_sampling']:
            result['goal_type_summary'] = {}
            for label in ('static', 'dynamic'):
                selected = [attempt for attempt in attempts if (attempt['slot'] == 'static') == (label == 'static')]
                result['goal_type_summary'][label] = {'attempts': len(selected),
                    **{key + '_rate': float(np.mean([attempt[key] for attempt in selected])) if selected else None
                       for key in ('success', 'timeout', 'collision', 'route_violation')}}
            result['observed_static_fraction'] = sum(attempt['slot'] == 'static' for attempt in attempts) / len(attempts)
        (directory / f'{prefix}_task_attempts.json').write_text(json.dumps(attempts, indent=2) + '\n', encoding='utf-8')
    (directory / f"{prefix}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (directory / f"{prefix}_events.json").write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")
    with (directory / f"{prefix}_episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def evaluation_scalars(result):
    metrics = {}
    for side, summary in result["summary"].items():
        for name, value in summary.items():
            if value is not None and name != "episodes":
                metrics[f"evaluation/{side}/{name}"] = value
    for task, summary in result.get('task_summary', {}).items():
        for name, value in summary.items():
            if value is not None:
                metrics[f'evaluation/tasks/{task}/{name}'] = value
    for label, summary in result.get('goal_type_summary', {}).items():
        for name, value in summary.items():
            if value is not None:
                metrics[f'evaluation/goal_types/{label}/{name}'] = value
    if 'observed_static_fraction' in result:
        metrics['evaluation/observed_static_fraction'] = result['observed_static_fraction']
    return metrics
