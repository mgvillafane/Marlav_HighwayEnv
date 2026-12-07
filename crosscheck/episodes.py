"""Run episodes, summarise them, and define the fixed test set shared by every model."""
import csv
import json

import numpy as np
import torch

from baseline_dynamic_waypoint.config import SLOTS

MONITORING = [{"seed": seed} for seed in range(10_000, 10_100)]  # base's own seeds: learning curves only.
FIRST_TEST_SEED, TEST_EPISODES_PER_GOAL = 120_000, 25
# One fresh seed per episode, goals in a fixed cycle: 25 each of FRONT, BACK, LEFT and RIGHT.
TEST_SET = [{"seed": FIRST_TEST_SEED + i, "slot": SLOTS[i % len(SLOTS)]}
            for i in range(TEST_EPISODES_PER_GOAL * len(SLOTS))]


def run_episodes(env, model, episodes, deterministic=True):
    rows = []
    for episode in episodes:
        options = {"slot": episode["slot"]} if "slot" in episode else None
        observation, info = env.reset(seed=episode["seed"], options=options)
        scenario, reward_total, length, done = info["initial_scenario"], 0.0, 0, False
        if not deterministic:
            torch.manual_seed(episode["seed"])
        while not done:
            action = model.predict(observation, deterministic=deterministic)[0]
            observation, reward, terminated, truncated, info = env.step(int(action))
            reward_total, length, done = reward_total + reward, length + 1, terminated or truncated
        rows.append({"seed": episode["seed"], **scenario, "success": int(info["is_success"]),
                     "crash": int(info["is_collision"]), "timeout": int(info["is_timeout"]),
                     "seconds": info["elapsed_time"], "decisions": length, "reward": reward_total})
    return rows


def summarize(rows):
    successes = [row["seconds"] for row in rows if row["success"]]
    goals = {slot: [row for row in rows if row["slot"] == slot] for slot in SLOTS}
    return {"episodes": len(rows), "success": sum(row["success"] for row in rows),
            "crash": sum(row["crash"] for row in rows), "timeout": sum(row["timeout"] for row in rows),
            "mean_seconds_to_success": float(np.mean(successes)) if successes else None,
            "mean_reward": float(np.mean([row["reward"] for row in rows])),
            "by_goal": {slot: {"episodes": len(group), "success": sum(row["success"] for row in group),
                               "crash": sum(row["crash"] for row in group)}
                        for slot, group in goals.items()}}


def save(directory, name, rows, **details):
    summary = {**details, **summarize(rows)}
    (directory / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (directory / f"{name}_episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary
