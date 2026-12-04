"""After training: paired independent evaluation, fixed LEFT/RIGHT videos and a report."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="ppo_sequence_overtake_seed7_1m")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    from task_wrapper.demo import ROOT
    directory = ROOT / "task_wrapper/results" / args.run
    launch_log = ROOT / "task_wrapper/results/launches" / args.run / "training_stdout.log"
    if args.wait:
        print("Waiting for the complete training run and final monitoring evaluation...", flush=True)
        while not (launch_log.exists() and "Completed: " in launch_log.read_text(encoding="utf-8", errors="replace")):
            time.sleep(10)
    metadata = json.loads((directory / "run.json").read_text())
    if metadata["status"] != "trained" or metadata["actual_timesteps"] != metadata["requested_timesteps"]:
        raise ValueError("Training must finish its requested budget before finalization.")
    import torch
    from stable_baselines3 import PPO
    from task_wrapper.demo import record
    from task_wrapper.evaluate import evaluate
    from task_wrapper.transfer import source_observation
    from task_wrapper.report import build_report
    torch.set_num_threads(1)
    model_path = ROOT / "task_wrapper/models" / f"{args.run}.zip"
    source_path = Path(metadata["initialization"]["model"])
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == metadata["initialization"]["sha256"]
    source = PPO.load(source_path, device="cpu")

    class OriginalGoalPolicy:
        """Equivalent to the verified zero-input expansion before sequence training."""
        def predict(self, observation, deterministic=True):
            return source.predict(source_observation(observation, source.observation_space),
                                  deterministic=deterministic)

    print("Independent evaluation of original policy on 100 new paired scenarios...", flush=True)
    before = evaluate(OriginalGoalPolicy(), metadata["environment"], directory,
                      episodes=100, seed=20000, prefix="holdout_before")
    print(json.dumps(before["summary"]), flush=True)
    del source
    model = PPO.load(model_path, device="cpu")
    print("Independent evaluation of final 1M policy on the same scenarios...", flush=True)
    after = evaluate(model, metadata["environment"], directory, episodes=100, seed=20000, prefix="holdout")
    print(json.dumps(after["summary"]), flush=True)
    # Check scenario equality, beyond merely sharing reset seed numbers.
    import csv
    with (directory / "holdout_before_episodes.csv").open(newline="") as handle:
        initial = list(csv.DictReader(handle))
    with (directory / "holdout_episodes.csv").open(newline="") as handle:
        final = list(csv.DictReader(handle))
    for a, b in zip(initial, final, strict=True):
        assert all(a[key] == b[key] for key in ("seed", "side", "ego_lane", "anchor_lane", "anchor_speed", "anchor_gap"))
    for side in ("left", "right"):
        print(f"Recording fixed demonstration on {side.upper()}...", flush=True)
        record(model_path, directory / "videos" / side, side=side, seed=7)
    build_report(directory)
    (directory / "finalization.json").write_text(json.dumps({
        "status": "complete", "actual_training_steps": metadata["actual_timesteps"],
        "independent_evaluation_seeds": [20000, 20099], "scenario_pairing_verified": True,
        "example_seed": 7, "example_sides": ["left", "right"],
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")
    print("Finalization complete.", flush=True)


if __name__ == "__main__":
    main()
