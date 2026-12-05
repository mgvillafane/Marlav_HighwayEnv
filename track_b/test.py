"""Final test of a Track B stage: every final model once on the stage's fresh seed range, deterministic.

    python -B track_b/test.py --stage b1
    python -B track_b/test.py --stage b2   # B2's final models and B1's, all on B2's range (stages.py `test.runs`)

Uses task_wrapper.evaluate.evaluate unchanged; writes test_<first seed>*.json/csv into each run's results folder.
A test set is used once: a run that already has its test file is refused.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from track_b.stages import STAGES, model_path, run_dir, run_name, test_runs


def test_one(job):
    name, first_seed, episodes = job
    import torch
    from stable_baselines3 import PPO
    from task_wrapper.evaluate import evaluate
    torch.set_num_threads(1)
    configuration = json.loads((run_dir(name) / "run.json").read_text())["environment"]
    model = PPO.load(model_path(name), device="cpu")
    result = evaluate(model, configuration, run_dir(name), episodes=episodes, seed=first_seed,
                      prefix=f"test_{first_seed}", progress_every=100)
    overall = result["summary"]["overall"]
    return name, overall["success_rate"], overall["collision_rate"], overall["average_completed_tasks"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    args = parser.parse_args()
    test = STAGES[args.stage]["test"]
    jobs = []
    names = [run_name(stage, arm, seed) for stage, arm in test_runs(args.stage) for seed in STAGES[stage]["seeds"]]
    for name in names:
        meta = json.loads((run_dir(name) / "run.json").read_text())
        if meta["status"] != "trained" or not model_path(name).exists():
            sys.exit(f"{name} has not finished training ({meta['status']}).")
        if (run_dir(name) / f"test_{test['first_seed']}.json").exists():
            sys.exit(f"{name} was already tested on {test['first_seed']}+; a test set is used once.")
        jobs.append((name, test["first_seed"], test["episodes"]))
    with Pool(len(jobs)) as pool:
        for name, success, collision, tasks in pool.imap_unordered(test_one, jobs):
            print(f"{name:32s} all-six {success:6.1%}  collision {collision:6.1%}  tasks {tasks:.2f}", flush=True)


if __name__ == "__main__":
    main()
