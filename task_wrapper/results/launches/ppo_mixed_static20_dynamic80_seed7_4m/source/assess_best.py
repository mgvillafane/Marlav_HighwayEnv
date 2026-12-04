"""Assess the already-selected monitoring checkpoint on the independent cases."""
import argparse
import json
import os
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="ppo_sequence_overtake_seed7_1m")
    args = parser.parse_args()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import torch
    from stable_baselines3 import PPO
    from task_wrapper.demo import ROOT, record
    from task_wrapper.evaluate import evaluate
    from task_wrapper.report import build_report
    torch.set_num_threads(1)
    directory = ROOT / "task_wrapper/results" / args.run
    metadata = json.loads((directory / "run.json").read_text())
    best = json.loads((directory / "best_evaluation.json").read_text())
    model_path = ROOT / "task_wrapper/models" / f"{args.run}_best.zip"
    snapshot = json.loads(model_path.with_suffix(".json").read_text())
    assert snapshot["actual_timesteps"] == best["step"]
    model = PPO.load(model_path, device="cpu")
    result = evaluate(model, metadata["environment"], directory, episodes=100, seed=20000, prefix="holdout_best")
    print(f"Best checkpoint ({best['step']:,}) independent evaluation: " + json.dumps(result["summary"]), flush=True)
    record(model_path, directory / "videos/best_left", side="left", seed=7)
    while not (directory / "finalization.json").exists():
        time.sleep(5)
    build_report(directory)
    print("Best-checkpoint assessment complete.", flush=True)


if __name__ == "__main__":
    main()
