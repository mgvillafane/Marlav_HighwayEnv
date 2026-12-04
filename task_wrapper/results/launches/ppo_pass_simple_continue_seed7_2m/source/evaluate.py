"""Deterministic paired sequence evaluation; raw episodes and full stage events are retained."""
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
            "front_completion_rate": sum(row["success"] for row in selected) / n,
            "average_reward": float(np.mean([row["reward"] for row in selected])),
            "average_completed_tasks": float(np.mean([row["completed_tasks"] for row in selected])),
            "average_success_seconds": float(np.mean([row["elapsed_seconds"] for row in selected if row["success"]]))
            if any(row["success"] for row in selected) else None,
        }
    return {"overall": group(rows), **{side: group([row for row in rows if row["side"] == side])
                                      for side in ("left", "right")},
            **{f'plan_{plan}': group([row for row in rows if row.get('plan') == plan])
               for plan in sorted({row['plan'] for row in rows if 'plan' in row})}}


def evaluate(model, configuration, directory, *, episodes=100, seed=10000, prefix="evaluation"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows, events = [], []
    env = make_sequence_env(configuration)
    try:
        for index in range(episodes):
            side = ("left", "right")[index % 2]
            obs, initial = env.reset(seed=seed + index, options={"passing_side": side})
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
                         **({'plan': info['sampled_plan']} if 'sampled_plan' in info else {}),
                         'back_completed': int(any(event['slot'] == 'back' for event in info['task_history'])),
                         'side_completed': int(any(event['slot'] in ('left', 'right') for event in info['task_history'])),
                         'pass_completed': int(any(event['slot'].startswith('pass_') for event in info['task_history'])),
                         "success": int(info["is_success"]), "collision": int(info["is_collision"]),
                         "timeout": int(info["is_timeout"]), "anchor_lost": int(info["is_anchor_lost"]),
                         "route_violation": int(info.get("is_route_violation", False)), "task_count": info["task_count"],
                         "completed_tasks": info["completed_tasks"], "steps": steps,
                         "elapsed_seconds": info["elapsed_time"], "reward": reward_sum})
            events.append({"seed": seed + index, "side": side, "events": info["task_history"]})
    finally:
        env.close()
    result = {"first_seed": seed, "episodes": episodes, "balanced_explicit_sides": True,
              "deterministic": True, "summary": summarize(rows)}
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
    return metrics
